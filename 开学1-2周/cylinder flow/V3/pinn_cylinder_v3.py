import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.fft import fft, fftfreq

# ==========================================
# 0. 环境与路径设定
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f">>> 实验启动 (V3 物理强化版) | 设备: {device} | 任务: Re=100")

SAVE_DIR = "/root/autodl-tmp/PINN_Study"
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SAVE_DIR, "pinn_cylinder_v3.pth")

# ==========================================
# 1. 无量纲化物理参数
# ==========================================
RE = 100.0
NU = 1.0 / RE        
U_INF = 1.0          
D = 1.0              
R = D / 2.0          

X_MIN, X_MAX = -10.0, 20.0
Y_MIN, Y_MAX = -10.0, 10.0
T_MAX = 20.0         

# ==========================================
# 2. 网络架构 (继承 V2 的残差结构)
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Tanh()
    def forward(self, x):
        identity = x
        out = self.activation(self.linear1(x))
        out = self.activation(self.linear2(out))
        return out + identity

class CylinderPINN_v3(nn.Module):
    def __init__(self, num_res_blocks=6, hidden_dim=128):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(3, hidden_dim), nn.Tanh())
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_res_blocks)])
        self.output_layer = nn.Linear(hidden_dim, 3) 
        
    def forward(self, x, y, t):
        out = self.input_layer(torch.cat([x, y, t], dim=1))
        for block in self.res_blocks:
            out = block(out)
        out = self.output_layer(out)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

# ==========================================
# 3. 物理残差计算 (引入动态权重与稳定性修复)
# ==========================================
def compute_pde_loss(model, x, y, t):
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    u, v, p = model(x, y, t)
    
    def grad(val, target):
        # 增加 retain_graph=True，防止二阶导数计算时图丢失
        return torch.autograd.grad(val.sum(), target, create_graph=True, retain_graph=True)[0]

    u_x, u_y, u_t = grad(u, x), grad(u, y), grad(u, t)
    v_x, v_y, v_t = grad(v, x), grad(v, y), grad(v, t)
    p_x, p_y = grad(p, x), grad(p, y)
    
    u_xx, u_yy = grad(u_x, x), grad(u_y, y)
    v_xx, v_yy = grad(v_x, x), grad(v_y, y)

    # 连续性方程 (硬约束)
    loss_cont = torch.mean((u_x + v_y)**2)
    # NS 方程
    eq_u = u_t + u*u_x + v*u_y + p_x - NU * (u_xx + u_yy)
    eq_v = v_t + u*v_x + v*v_y + p_y - NU * (v_xx + v_yy)
    loss_ns = torch.mean(eq_u**2 + eq_v**2)

    # 动态权重：强制连续性方程量级匹配
    w_cont = 1.0 / (loss_cont.detach() + 1e-6)
    w_ns = 1.0 / (loss_ns.detach() + 1e-6)
    
    return w_cont * loss_cont * 10.0, w_ns * loss_ns

# ==========================================
# 4. 采样策略 (引入分区采样与 IC 微扰)
# ==========================================
def sample_data(epoch, N_pde=30000, N_bc=4000):
    # --- A. PDE 采样：重点覆盖近壁/尾流区 ---
    N_pde_near = int(0.6 * N_pde)
    x_p_near = torch.rand(N_pde_near, 1) * 7.0 - 2.0  # x∈[-2, 5]
    y_p_near = torch.rand(N_pde_near, 1) * 6.0 - 3.0  # y∈[-3, 3]
    t_p_near = torch.rand(N_pde_near, 1) * T_MAX

    N_pde_far = N_pde - N_pde_near
    x_p_far = torch.rand(N_pde_far, 1) * (X_MAX - X_MIN) + X_MIN
    y_p_far = torch.rand(N_pde_far, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_p_far = torch.rand(N_pde_far, 1) * T_MAX

    x_p = torch.cat([x_p_near, x_p_far], dim=0)
    y_p = torch.cat([y_p_near, y_p_far], dim=0)
    t_p = torch.cat([t_p_near, t_p_far], dim=0)
    mask = (x_p**2 + y_p**2) > R**2
    x_p, y_p, t_p = x_p[mask].view(-1,1), y_p[mask].view(-1,1), t_p[mask].view(-1,1)

    # --- B. 初始条件 (IC)：打破对称性微扰 ---
    x_ic = torch.rand(N_bc, 1) * (X_MAX - X_MIN) + X_MIN
    y_ic = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_ic = torch.zeros(N_bc, 1)

    mask_upstream = x_ic < -1.0
    u_ic_target = torch.where(mask_upstream, 1.0, 0.0)
    
    # 横向微扰打破对称性 (amp 随 epoch 衰减)
    amp = 0.01 if epoch < 25000 else 0.001
    r_sq = x_ic**2 + y_ic**2
    v_ic_target = amp * torch.sin(np.pi * x_ic) * torch.exp(-r_sq)
    p_ic_target = torch.zeros_like(u_ic_target)

    # --- C. 边界条件 (BC) ---
    x_in = torch.full((N_bc, 1), X_MIN)
    y_in = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_in = torch.rand(N_bc, 1) * T_MAX

    x_out = torch.full((N_bc, 1), X_MAX)
    y_out = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_out = torch.rand(N_bc, 1) * T_MAX

    x_tb = torch.rand(N_bc, 1) * (X_MAX - X_MIN) + X_MIN
    y_tb = torch.cat([torch.full((N_bc//2, 1), Y_MAX), torch.full((N_bc//2, 1), Y_MIN)])
    t_tb = torch.rand(N_bc, 1) * T_MAX

    # 壁面均匀分布采样
    theta = torch.linspace(0, 2*np.pi, N_bc)[:, None]
    x_wall = R * torch.cos(theta)
    y_wall = R * torch.sin(theta)
    t_wall = torch.rand(N_bc, 1) * T_MAX

    return (x_p, y_p, t_p), (x_ic, y_ic, t_ic, u_ic_target, v_ic_target, p_ic_target), \
           (x_in, y_in, t_in), (x_out, y_out, t_out), (x_tb, y_tb, t_tb), (x_wall, y_wall, t_wall)

# ==========================================
# 5. 训练循环 (50,000 轮 Adam + L-BFGS)
# ==========================================
def train():
    model = CylinderPINN_v3().to(device)
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer_adam, step_size=10000, gamma=0.5)

    print(">>> 阶段 1: Adam 物理启动...")
    for epoch in range(50001):
        optimizer_adam.zero_grad()
        pde, ic, inlet, out, tb, wall = sample_data(epoch)
        
        # 搬运数据
        pde_d = [d.to(device) for d in pde]
        x_ic_d, y_ic_d, t_ic_d, u_ict, v_ict, p_ict = [d.to(device) for d in ic]
        inlet_d = [d.to(device) for d in inlet]
        wall_d = [d.to(device) for d in wall]
        out_d = [d.to(device).requires_grad_(True) if i==0 else d.to(device) for i, d in enumerate(out)]
        tb_d = [d.to(device).requires_grad_(True) if i==1 else d.to(device) for i, d in enumerate(tb)]

        # Loss 计算
        l_cont, l_ns = compute_pde_loss(model, *pde_d)
        
        u_ic, v_ic, p_ic = model(x_ic_d, y_ic_d, t_ic_d)
        loss_ic = torch.mean((u_ic - u_ict)**2 + (v_ic - v_ict)**2 + (p_ic - p_ict)**2)
        
        u_in, v_in, _ = model(*inlet_d)
        loss_in = torch.mean((u_in - 1.0)**2 + v_in**2)
        
        u_w, v_w, _ = model(*wall_d)
        loss_wall = torch.mean(u_w**2 + v_w**2) * 2.0  # 强化壁面约束

        # 出口与上下边界
        u_o, v_o, _ = model(*out_d)
        u_x_o = torch.autograd.grad(u_o.sum(), out_d[0], create_graph=True)[0]
        v_x_o = torch.autograd.grad(v_o.sum(), out_d[0], create_graph=True)[0]
        loss_out = torch.mean(u_x_o**2 + v_x_o**2)

        u_tb, v_tb, _ = model(*tb_d)
        u_y_tb = torch.autograd.grad(u_tb.sum(), tb_d[1], create_graph=True)[0]
        loss_tb = torch.mean(u_y_tb**2 + v_tb**2)

        # 总体加权 Loss
        loss = 1.0 * (l_cont + l_ns) + 100.0 * (loss_ic + loss_in + loss_wall + loss_out + loss_tb)
        
        loss.backward()
        optimizer_adam.step()
        scheduler.step()

        if epoch % 2000 == 0:
            print(f"Epoch {epoch:5d} | Total: {loss.item():.4e} | PDE: {l_ns.item():.4e}")

    print(">>> 阶段 2: L-BFGS 精细打磨...")
    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=2000, history_size=50, line_search_fn="strong_wolfe")
    
    def closure():
        optimizer_lbfgs.zero_grad()
        # L-BFGS 使用 50000 轮时的采样
        pde, ic, inlet, out, tb, wall = sample_data(50000)
        pde_d = [d.to(device) for d in pde]
        x_ic_d, y_ic_d, t_ic_d, u_ict, v_ict, p_ict = [d.to(device) for d in ic]
        inlet_d = [d.to(device) for d in inlet]
        wall_d = [d.to(device) for d in wall]
        out_d = [d.to(device).requires_grad_(True) if i==0 else d.to(device) for i, d in enumerate(out)]
        tb_d = [d.to(device).requires_grad_(True) if i==1 else d.to(device) for i, d in enumerate(tb)]

        l_cont, l_ns = compute_pde_loss(model, *pde_d)
        u_ic, v_ic, p_ic = model(x_ic_d, y_ic_d, t_ic_d)
        loss_ic = torch.mean((u_ic - u_ict)**2 + (v_ic - v_ict)**2 + (p_ic - p_ict)**2)
        u_in, v_in, _ = model(*inlet_d)
        loss_in = torch.mean((u_in - 1.0)**2 + v_in**2)
        u_w, v_w, _ = model(*wall_d)
        loss_wall = torch.mean(u_w**2 + v_w**2) * 2.0
        
        loss = 1.0 * (l_cont + l_ns) + 100.0 * (loss_ic + loss_in + loss_wall)
        loss.backward()
        return loss

    optimizer_lbfgs.step(closure)
    torch.save(model.state_dict(), MODEL_PATH)
    return model

# ==========================================
# 6. 后处理 (修正 Cd 与 St 计算)
# ==========================================
def run_analysis(model):
    model.eval()
    t_fixed = 18.0
    print(f"\n>>> 后处理报告 (t={t_fixed})")

    # 绘制涡量图
    x = np.linspace(-2, 10, 300)
    y = np.linspace(-4, 4, 150)
    X, Y = np.meshgrid(x, y)
    X_f = torch.tensor(X.flatten()[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    Y_f = torch.tensor(Y.flatten()[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    T_f = torch.full_like(X_f, t_fixed)

    u, v, p = model(X_f, Y_f, T_f)
    u_y = torch.autograd.grad(u.sum(), Y_f, retain_graph=True)[0]
    v_x = torch.autograd.grad(v.sum(), X_f)[0]
    omega = (v_x - u_y).detach().cpu().numpy().reshape(150, 300)

    plt.figure(figsize=(12, 5))
    plt.contourf(X, Y, omega, levels=100, cmap='RdBu_r', vmin=-2, vmax=2)
    plt.colorbar()
    plt.gca().add_patch(plt.Circle((0, 0), R, color='black'))
    plt.savefig(os.path.join(SAVE_DIR, "vorticity_final_v3.png"), dpi=300)

    # 阻力系数 Cd
    theta = np.linspace(0, 2*np.pi, 500)
    xs, ys = R * np.cos(theta), R * np.sin(theta)
    xs_t = torch.tensor(xs[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    ys_t = torch.tensor(ys[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    u_s, v_s, p_s = model(xs_t, ys_t, torch.full_like(xs_t, t_fixed))
    
    u_y_s = torch.autograd.grad(u_s.sum(), ys_t, retain_graph=True)[0]
    v_x_s = torch.autograd.grad(v_s.sum(), xs_t)[0]
    p_np = p_s.detach().cpu().numpy().flatten()
    tau_w = (NU * (u_y_s + v_x_s)).detach().cpu().numpy().flatten()
    
    cd_p = np.trapezoid(p_np * np.cos(theta), theta) * R
    cd_v = np.trapezoid(tau_w * np.sin(theta), theta) * R
    Cd = (cd_p + cd_v) * 2.0 

    # Strouhal Number
    t_series = np.linspace(5, 20, 300)
    v_pts = []
    for ti in t_series:
        _, v_ti, _ = model(torch.tensor([[2.0]], device=device), torch.tensor([[0.5]], device=device), torch.tensor([[ti]], device=device, dtype=torch.float32))
        v_pts.append(v_ti.item())
    yf = fft(np.array(v_pts) - np.mean(v_pts))
    xf = fftfreq(300, t_series[1]-t_series[0])[:150]
    St = xf[np.argmax(np.abs(yf[:150]))] * (2*R) / 1.0

    print(f"--- V3 结果 ---")
    print(f"Cd: {abs(Cd):.4f}, St: {St:.4f}")
    with open(os.path.join(SAVE_DIR, "analysis_report_v3.txt"), "w") as f:
        f.write(f"Cd: {abs(Cd):.4f}\nSt: {St:.4f}")

if __name__ == "__main__":
    net = train()
    run_analysis(net)
    os.system("/usr/bin/shutdown")
