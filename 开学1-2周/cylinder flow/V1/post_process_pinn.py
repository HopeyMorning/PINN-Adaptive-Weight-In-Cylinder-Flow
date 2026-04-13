import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.fft import fft, fftfreq

# ==========================================
# 1. 环境与模型定义 (必须与训练代码一致)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/autodl-tmp/PINN_Study"
MODEL_PATH = os.path.join(SAVE_DIR, "pinn_cylinder_final.pth")

RE = 100.0
NU = 1.0 / RE
R = 0.5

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
# 2. 核心后处理函数
# ==========================================
def run_analysis(model):
    model.eval()
    t_fixed = 15.0  # 分析时刻
    print(f">>> 开始后处理分析 | 时刻 t={t_fixed}")

    # --- A. 涡量场渲染 (修复了 retain_graph 错误) ---
    x = np.linspace(-2, 10, 300)
    y = np.linspace(-4, 4, 150)
    X, Y = np.meshgrid(x, y)
    X_f = torch.tensor(X.flatten()[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    Y_f = torch.tensor(Y.flatten()[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    T_f = torch.full_like(X_f, t_fixed)

    u, v, p = model(X_f, Y_f, T_f)
    # 修复 RuntimeError 的关键：第一步求导加 retain_graph=True
    u_y = torch.autograd.grad(u.sum(), Y_f, retain_graph=True)[0]
    v_x = torch.autograd.grad(v.sum(), X_f)[0]
    omega = (v_x - u_y).detach().cpu().numpy().reshape(150, 300)

    plt.figure(figsize=(12, 5))
    plt.contourf(X, Y, omega, levels=100, cmap='RdBu_r', vmin=-2, vmax=2)
    plt.colorbar(label='Vorticity')
    plt.gca().add_patch(plt.Circle((0, 0), R, color='black'))
    plt.title(f"Vorticity Map at t={t_fixed}")
    plt.savefig(os.path.join(SAVE_DIR, "vorticity_final.png"), dpi=300)

    # --- B. 阻力系数 Cd 计算 (圆柱表面积分) ---
    theta = np.linspace(0, 2*np.pi, 500)
    xs = R * np.cos(theta)
    ys = R * np.sin(theta)
    
    xs_t = torch.tensor(xs[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    ys_t = torch.tensor(ys[:, None], dtype=torch.float32).to(device).requires_grad_(True)
    ts_t = torch.full_like(xs_t, t_fixed)
    
    u_s, v_s, p_s = model(xs_t, ys_t, ts_t)
    
    # 计算剪应力需导数
    u_x = torch.autograd.grad(u_s.sum(), xs_t, retain_graph=True)[0]
    u_y = torch.autograd.grad(u_s.sum(), ys_t, retain_graph=True)[0]
    v_x = torch.autograd.grad(v_s.sum(), xs_t, retain_graph=True)[0]
    v_y = torch.autograd.grad(v_s.sum(), ys_t, retain_graph=True)[0]
    
    p_np = p_s.detach().cpu().numpy().flatten()
    # 简化版剪应力计算 (tau_xy)
    tau_w = (NU * (u_y + v_x)).detach().cpu().numpy().flatten()
    
    # 压力阻力 + 摩擦阻力
    cd_p = np.trapz(p_np * np.cos(theta), theta) * R
    cd_v = np.trapz(tau_w * np.sin(theta), theta) * R
    Cd = (cd_p + cd_v) * 2.0  # 无量纲化因子
    print(f">>> 阻力系数 Cd: {abs(Cd):.4f}")

    # --- C. 分离点定位 ---
    # 寻找表面剪应力 tau_w 为 0 的位置 (通常在 90-180 度之间)
    idx_sep = np.argmin(np.abs(tau_w[250:450])) + 250
    sep_angle = theta[idx_sep] * 180 / np.pi
    print(f">>> 预测分离点角度: {sep_angle:.2f}°")

    # --- D. 斯特劳哈尔数 St 计算 (时间序列 FFT) ---
    print(">>> 正在进行时间序列采样以计算 St...")
    t_series = np.linspace(5, 20, 300)
    v_monitor = []
    # 采样点设在圆柱后方尾迹区 (x=2, y=0.5)
    test_x = torch.tensor([[2.0]], device=device)
    test_y = torch.tensor([[0.5]], device=device)
    
    for ti in t_series:
        _, v_ti, _ = model(test_x, test_y, torch.tensor([[ti]], device=device, dtype=torch.float32))
        v_monitor.append(v_ti.item())
    
    v_monitor = np.array(v_monitor)
    # FFT 变换
    dt = t_series[1] - t_series[0]
    yf = fft(v_monitor - np.mean(v_monitor))
    xf = fftfreq(len(t_series), dt)[:len(t_series)//2]
    psd = 2.0/len(t_series) * np.abs(yf[0:len(t_series)//2])
    
    freq = xf[np.argmax(psd)]
    St = freq * (2*R) / 1.0 # St = f*D/U
    print(f">>> 斯特劳哈尔数 St: {St:.4f}")

    # 保存计算报告
    with open(os.path.join(SAVE_DIR, "analysis_report.txt"), "w") as f:
        f.write(f"PINN Analysis Report (Re=100)\n")
        f.write(f"---------------------------\n")
        f.write(f"Drag Coefficient (Cd): {abs(Cd):.4f}\n")
        f.write(f"Strouhal Number (St): {St:.4f}\n")
        f.write(f"Separation Angle: {sep_angle:.2f} degrees\n")

# ==========================================
# 3. 执行
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"错误：找不到模型文件 {MODEL_PATH}")
    else:
        net = CylinderPINN().to(device)
        net.load_state_dict(torch.load(MODEL_PATH))
        run_analysis(net)
        print("\n>>> 分析完成！报告与图片已存至 /root/autodl-tmp/PINN_Study")
        print(">>> 即将执行自动关机...")
        os.system("/usr/bin/shutdown")
