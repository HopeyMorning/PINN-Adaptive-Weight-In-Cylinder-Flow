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
print(f">>> 实验启动 (V2 残差网络版) | 设备: {device} | 任务: Re=100 层流圆柱绕流")

SAVE_DIR = "/root/autodl-tmp/PINN_Study"
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SAVE_DIR, "pinn_cylinder_v2.pth")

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
# 2. PINN 网络架构 (引入残差连接 ResNet)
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
        return out + identity  # 残差相加

class CylinderPINN_v2(nn.Module):
    def __init__(self, num_res_blocks=6, hidden_dim=128):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(3, hidden_dim), nn.Tanh())
        
        # 6层带残差连接的隐藏层
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_res_blocks)])
        
        self.output_layer = nn.Linear(hidden_dim, 3) 
        
    def forward(self, x, y, t):
        out = self.input_layer(torch.cat([x, y, t], dim=1))
        for block in self.res_blocks:
            out = block(out)
        out = self.output_layer(out)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

# ==========================================
# 3. 物理残差计算与数据采样
# ==========================================
def compute_pde_loss(model, x, y, t):
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    u, v, p = model(x, y, t)
    
    def grad(val, target):
        return torch.autograd.grad(val.sum(), target, create_graph=True)[0]

    u_x, u_y, u_t = grad(u, x), grad(u, y), grad(u, t)
    v_x, v_y, v_t = grad(v, x), grad(v, y), grad(v, t)
    p_x, p_y = grad(p, x), grad(p, y)
    
    u_xx, u_yy = grad(u_x, x), grad(u_y, y)
    v_xx, v_yy = grad(v_x, x), grad(v_y, y)

    loss_cont = torch.mean((u_x + v_y)**2)
    eq_u = u_t + u*u_x + v*u_y + p_x - NU * (u_xx + u_yy)
    eq_v = v_t + u*v_x + v*v_y + p_y - NU * (v_xx + v_yy)
    loss_ns = torch.mean(eq_u**2 + eq_v**2)

    return loss_cont, loss_ns

def sample_data(N_pde=30000, N_bc=4000):
    x_p = torch.rand(N_pde, 1) * (X_MAX - X_MIN) + X_MIN
    y_p_half = torch.rand(N_pde // 2, 1) * Y_MAX
    y_p = torch.cat([y_p_half, -y_p_half], dim=0) 
    t_p = torch.rand(N_pde, 1) * T_MAX
    
    mask = (x_p**2 + y_p**2) > R**2
    x_p, y_p, t_p = x_p[mask].view(-1,1), y_p[mask].view(-1,1), t_p[mask].view(-1,1)

    x_ic = torch.rand(N_bc, 1) * (X_MAX - X_MIN) + X_MIN
    y_ic = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_ic = torch.zeros(N_bc, 1)

    x_in = torch.full((N_bc, 1), X_MIN)
    y_in = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_in = torch.rand(N_bc, 1) * T_MAX

    x_out = torch.full((N_bc, 1), X_MAX)
    y_out = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_out = torch.rand(N_bc, 1) * T_MAX

    x_tb = torch.rand(N_bc, 1) * (X_MAX - X_MIN) + X_MIN
    y_tb = torch.cat([torch.full((N_bc//2, 1), Y_MAX), torch.full((N_bc//2, 1), Y_MIN)])
    t_tb = torch.rand(N_bc, 1) * T_MAX

    theta = torch.rand(N_bc * 2, 1) * 2 * np.pi
    x_wall = R * torch.cos(theta)
    y_wall = R * torch.sin(theta)
    t_wall = torch.rand(N_bc * 2, 1) * T_MAX

    return (x_p, y_p, t_p), (x_ic, y_ic, t_ic), (x_in, y_in, t_in), \
           (x_out, y_out, t_out), (x_tb, y_tb, t_tb), (x_wall, y_wall, t_wall)

# ==========================================
# 4. 训练引擎 (Adam 5w轮 + L-BFGS + 权重调整)
# ==========================================
def train_model():
    model = CylinderPINN_v2().to(device)
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3) 
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer_adam, step_size=10000, gamma=0.5)
    
    epochs_adam = 50000  # 提升训练轮数
    print(f">>> 阶段 1: Adam 构建流场骨架 ({epochs_adam} 轮)...")
    
    for epoch in range(epochs_adam + 1):
        optimizer_adam.zero_grad()
        pde, ic, inlet, out, tb, wall = sample_data()
        
        pde_d = [d.to(device) for d in pde]
        ic_d = [d.to(device) for d in ic]
        inlet_d = [d.to(device) for d in inlet]
        wall_d = [d.to(device) for d in wall]
        out_d = [d.to(device).requires_grad_(True) if i==0 else d.to(device) for i, d in enumerate(out)]
        tb_d = [d.to(device).requires_grad_(True) if i==1 else d.to(device) for i, d in enumerate(tb)]

        l_cont, l_ns = compute_pde_loss(model, pde_d[0], pde_d[1], pde_d[2])
        
        u_ic, v_ic, p_ic = model(*ic_d)
        loss_ic = torch.mean((u_ic - 1.0)**2 + v_ic**2 + p_ic**2)
        
        u_in, v_in, _ = model(*inlet_d)
        loss_in = torch.mean((u_in - 1.0)**2 + v_in**2)
        
        u_w, v_w, _ = model(*wall_d)
        loss_wall = torch.mean(u_w**2 + v_w**2)

        u_o, v_o, _ = model(*out_d)
        u_x_o = torch.autograd.grad(u_o.sum(), out_d[0], create_graph=True)[0]
        v_x_o = torch.autograd.grad(v_o.sum(), out_d[0], create_graph=True)[0]
        loss_out = torch.mean(u_x_o**2 + v_x_o**2)

        u_tb, v_tb, _ = model(*tb_d)
        u_y_tb = torch.autograd.grad(u_tb.sum(), tb_d[1], create_graph=True)[0]
        loss_tb = torch.mean(u_y_tb**2 + v_tb**2)

        # 核心改动：边界和初值权重放大至 100 倍
        loss = 1.0 * (l_cont + l_ns) + 100.0 * (loss_ic + loss_in + loss_wall + loss_out + loss_tb)
        loss.backward()
        optimizer_adam.step()
        scheduler.step()
        
        if epoch % 2000 == 0:
            print(f"Adam Epoch {epoch:5d} | Total Loss: {loss.item():.4e} | PDE: {l_ns.item():.4e}")

    print("\n>>> 阶段 2: L-BFGS 二阶精细化打磨...")
    pde, ic, inlet, out, tb, wall = sample_data(N_pde=30000, N_bc=4000)
    pde_d = [d.to(device) for d in pde]
    ic_d = [d.to(device) for d in ic]
    inlet_d = [d.to(device) for d in inlet]
    wall_d = [d.to(device) for d in wall]
    out_d = [d.to(device).requires_grad_(True) if i==0 else d.to(device) for i, d in enumerate(out)]
    tb_d = [d.to(device).requires_grad_(True) if i==1 else d.to(device) for i, d in enumerate(tb)]

    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=2000, tolerance_grad=1e-6, tolerance_change=1e-9, history_size=50, line_search_fn="strong_wolfe")

    global lbfgs_iter
    lbfgs_iter = 0

    def closure():
        global lbfgs_iter
        optimizer_lbfgs.zero_grad()
        
        l_cont, l_ns = compute_pde_loss(model, pde_d[0], pde_d[1], pde_d[2])
        
        u_ic, v_ic, p_ic = model(*ic_d)
        loss_ic = torch.mean((u_ic - 1.0)**2 + v_ic**2 + p_ic**2)
        
        u_in, v_in, _ = model(*inlet_d)
        loss_in = torch.mean((u_in - 1.0)**2 + v_in**2)
        
        u_w, v_w, _ = model(*wall_d)
        loss_wall = torch.mean(u_w**2 + v_w**2)

        u_o, v_o, _ = model(*out_d)
        u_x_o = torch.autograd.grad(u_o.sum(), out_d[0], create_graph=True)[0]
        v_x_o = torch.autograd.grad(v_o.sum(), out_d[0], create_graph=True)[0]
        loss_out = torch.mean(u_x_o**2 + v_x_o**2)

        u_tb, v_tb, _ = model(*tb_d)
        u_y_tb = torch.autograd.grad(u_tb.sum(), tb_d[1], create_graph=True)[0]
        loss_tb = torch.mean(u_y_tb**2 + v_tb**2)

        loss = 1.0 * (l_cont + l_ns) + 100.0 * (loss_ic + loss_in + loss_wall + loss_out + loss_tb)
        loss.backward()
        
        lbfgs_iter += 1
        if lbfgs_iter % 200 == 0:
            print(f"L-BFGS Iter {lbfgs_iter:5d} | Loss: {loss.item():.4e}")
        return loss

    optimizer_lbfgs.step(closure)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f">>> 模型已成功保存至: {MODEL_PATH}")
    return model

# ==========================================
# 5. 后处理与评估分析 (修复版)
# ==========================================
def run_analysis(model):
    model.eval()
    t_fixed = 15.0  
    print(f"\n>>> 开始后处理分析 | 时刻 t={t_fixed}")

    # A. 涡量场渲染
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
    plt.colorbar(label='Vorticity')
    plt.gca().add_patch(plt.Circle((0, 0), R, color='black'))
    plt.title(f"Vorticity Map at t={t_fixed} (V2)")
    plt.savefig(os.path.join(SAVE_DIR, "vorticity_final_v2.png"), dpi=300)

    # B. 阻力系数 Cd 计算 
    theta = np.linspace(0, 2*np.pi, 500)
    xs = R * np.cos(theta)
    ys = R * np.sin(theta)
    
    xs_t = torch.tensor(xs[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    ys_t = torch.tensor(ys[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    ts_t = torch.full_like(xs_t, t_fixed)
    
    u_s, v_s, p_s = model(xs_t, ys_t, ts_t)
    
    u_y = torch.autograd.grad(u_s.sum(), ys_t, retain_graph=True)[0]
    v_x = torch.autograd.grad(v_s.sum(), xs_t, retain_graph=True)[0]
    
    p_np = p_s.detach().cpu().numpy().flatten()
    tau_w = (NU * (u_y + v_x)).detach().cpu().numpy().flatten()
    
    # 修复：使用 np.trapezoid 替代 np.trapz
    cd_p = np.trapezoid(p_np * np.cos(theta), theta) * R
    cd_v = np.trapezoid(tau_w * np.sin(theta), theta) * R
    Cd = (cd_p + cd_v) * 2.0  
    print(f">>> 阻力系数 Cd: {abs(Cd):.4f}")

    # C. 分离点定位
    idx_sep = np.argmin(np.abs(tau_w[250:450])) + 250
    sep_angle = theta[idx_sep] * 180 / np.pi
    print(f">>> 预测分离点角度: {sep_angle:.2f}°")

    # D. 斯特劳哈尔数 St 计算
    print(">>> 正在进行时间序列采样以计算 St...")
    t_series = np.linspace(5, 20, 300)
    v_monitor = []
    test_x = torch.tensor([[2.0]], device=device)
    test_y = torch.tensor([[0.5]], device=device)
    
    for ti in t_series:
        # 修复：明确指定 dtype 为 float32
        _, v_ti, _ = model(test_x, test_y, torch.tensor([[ti]], device=device, dtype=torch.float32))
        v_monitor.append(v_ti.item())
    
    v_monitor = np.array(v_monitor)
    dt = t_series[1] - t_series[0]
    yf = fft(v_monitor - np.mean(v_monitor))
    xf = fftfreq(len(t_series), dt)[:len(t_series)//2]
    psd = 2.0/len(t_series) * np.abs(yf[0:len(t_series)//2])
    
    freq = xf[np.argmax(psd)]
    St = freq * (2*R) / 1.0 
    print(f">>> 斯特劳哈尔数 St: {St:.4f}")

    with open(os.path.join(SAVE_DIR, "analysis_report_v2.txt"), "w") as f:
        f.write(f"PINN Analysis Report V2 (Re=100)\n")
        f.write(f"---------------------------\n")
        f.write(f"Drag Coefficient (Cd): {abs(Cd):.4f}\n")
        f.write(f"Strouhal Number (St): {St:.4f}\n")
        f.write(f"Separation Angle: {sep_angle:.2f} degrees\n")

# ==========================================
# 6. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 1. 训练模型
    net = train_model()
    # 2. 自动运行后处理
    run_analysis(net)
    
    print("\n>>> V2版本所有任务执行完毕！报告与图片已存至 /root/autodl-tmp/PINN_Study")
    print(">>> 即将执行自动关机...")
    # 自动关机指令
    os.system("/usr/bin/shutdown")
