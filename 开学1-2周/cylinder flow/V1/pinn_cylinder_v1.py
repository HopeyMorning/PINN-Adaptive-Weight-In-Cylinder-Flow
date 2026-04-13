import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 0. 环境与路径设定 (修改为云端适用)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f">>> 实验启动 | 设备: {device} | 任务: Re=100 层流圆柱绕流")

# 设定 Linux 云端保存路径 (数据盘不随实例重置而丢失)
SAVE_DIR = "/root/autodl-tmp/PINN_Study"
os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================
# 1. 无量纲化物理参数
# ==========================================
RE = 100.0
NU = 1.0 / RE        # 运动粘度
U_INF = 1.0          # 来流速度
D = 1.0              # 圆柱直径
R = D / 2.0          # 圆柱半径

# 计算域
X_MIN, X_MAX = -10.0, 20.0
Y_MIN, Y_MAX = -10.0, 10.0
T_MAX = 20.0         # 覆盖至少 3 个涡脱落周期

# ==========================================
# 2. PINN 网络架构
# ==========================================
class CylinderPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 3) 
        )
    
    def forward(self, x, y, t):
        out = self.net(torch.cat([x, y, t], dim=1))
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

# ==========================================
# 3. 物理残差计算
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

# ==========================================
# 4. 强化的边界与初始采样 (适配 RTX 5090，大幅提升点数)
# ==========================================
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
# 5. 两阶段训练引擎 (Adam + 补充的 L-BFGS)
# ==========================================
def train_model():
    model = CylinderPINN().to(device)
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3) 
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer_adam, step_size=5000, gamma=0.5)
    
    print(">>> 阶段 1: Adam 构建流场骨架 (15000 轮)...")
    for epoch in range(15001):
        optimizer_adam.zero_grad()
        pde, ic, inlet, out, tb, wall = sample_data()
        
        # 将数据传到 GPU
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

        loss = 1.0 * (l_cont + l_ns) + 20.0 * (loss_ic + loss_in + loss_wall + loss_out + loss_tb)
        loss.backward()
        optimizer_adam.step()
        scheduler.step()
        
        if epoch % 1000 == 0:
            print(f"Adam Epoch {epoch:5d} | Loss: {loss.item():.4e} | PDE: {l_ns.item():.4e}")

    print("\n>>> 阶段 2: L-BFGS 二阶精细化打磨 (压榨 5090 算力)...")
    # L-BFGS 需要固定一批点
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

        loss = 1.0 * (l_cont + l_ns) + 20.0 * (loss_ic + loss_in + loss_wall + loss_out + loss_tb)
        loss.backward()
        
        lbfgs_iter += 1
        if lbfgs_iter % 100 == 0:
            print(f"L-BFGS Iter {lbfgs_iter:5d} | Loss: {loss.item():.4e}")
        return loss

    optimizer_lbfgs.step(closure)
    
    # 保存模型到数据盘
    model_path = os.path.join(SAVE_DIR, "pinn_cylinder_final.pth")
    torch.save(model.state_dict(), model_path)
    print(f">>> 模型已成功保存至: {model_path}")
    return model

# ==========================================
# 6. 后处理：计算并绘制涡量场 (Vorticity)
# ==========================================
def visualize_vorticity(model, t_val=15.0):
    model.eval()
    print(f">>> 正在渲染 t={t_val} 时的涡量场...")
    
    x = np.linspace(-2, 10, 200)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    
    X_f = torch.tensor(X.flatten()[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    Y_f = torch.tensor(Y.flatten()[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    T_f = torch.full_like(X_f, t_val)
    
    u, v, p = model(X_f, Y_f, T_f)
    
    u_y = torch.autograd.grad(u.sum(), Y_f, create_graph=False)[0]
    v_x = torch.autograd.grad(v.sum(), X_f, create_graph=False)[0]
    omega = (v_x - u_y).detach().cpu().numpy().reshape(100, 200)
    
    plt.figure(figsize=(10, 4))
    plt.contourf(X, Y, omega, levels=50, cmap='RdBu_r', vmin=-2, vmax=2)
    plt.colorbar(label='Vorticity')
    circle = plt.Circle((0, 0), R, color='black')
    plt.gca().add_patch(circle)
    plt.title(f"Vorticity Field (Re={RE}, t={t_val})")
    plt.xlabel('x / D')
    plt.ylabel('y / D')
    plt.tight_layout()
    
    # 保存图片到数据盘
    img_path = os.path.join(SAVE_DIR, "vorticity_t15.png")
    plt.savefig(img_path, dpi=300)
    print(f">>> 图像已保存至 {img_path}")

if __name__ == "__main__":
    net = train_model()
    visualize_vorticity(net, t_val=15.0)
    
    print("\n>>> 所有任务执行完毕，准备断电关机以节省资金...")
    # 执行云端实例关机命令
    os.system("/usr/bin/shutdown")
