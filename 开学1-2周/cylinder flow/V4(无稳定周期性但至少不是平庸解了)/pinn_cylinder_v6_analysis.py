"""
V6 后处理脚本 —— 独立运行，加载已有 pth 文件
输出：
  1. vorticity_v6.png        涡量场 (t=18)
  2. velocity_v6.png         速度 u/v 场 (t=18)
  3. pressure_v6.png         压力场 (t=18)
  4. probe_v6.png            探针 v(t) 时间序列
  5. vortex_snapshots_v6.png 涡量场时间快照 (t=6,9,12,15,18)
  6. report_v6.txt           量化指标：Cd, Cl, St, 分离点
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

# ==========================================
# 0. 路径 & 设备
# ==========================================
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR  = "/root/autodl-tmp/PINN_Study"
MODEL_PATH = os.path.join(SAVE_DIR, "pinn_cylinder_v6.pth")

RE    = 100.0
NU    = 1.0 / RE
U_INF = 1.0
D     = 1.0
R     = D / 2.0
X_MIN, X_MAX = -10.0, 20.0
Y_MIN, Y_MAX = -10.0, 10.0

# ==========================================
# 1. 网络定义（与训练脚本完全一致）
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.Tanh()

    def forward(self, x):
        return x + self.act(self.linear2(self.act(self.linear1(x))))


class CylinderPINN_v6(nn.Module):
    def __init__(self, num_res_blocks=6, hidden_dim=128):
        super().__init__()
        self.input_layer  = nn.Sequential(nn.Linear(3, hidden_dim), nn.Tanh())
        self.res_blocks   = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_res_blocks)])
        self.output_layer = nn.Linear(hidden_dim, 3)
        self.x_min, self.x_max = X_MIN, X_MAX
        self.y_min, self.y_max = Y_MIN, Y_MAX
        self.t_scale = 18.0

    def set_t_scale(self, t_scale: float):
        self.t_scale = t_scale

    def forward(self, x, y, t):
        x_n = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0
        y_n = 2.0 * (y - self.y_min) / (self.y_max - self.y_min) - 1.0
        t_n = 2.0 * t / self.t_scale - 1.0
        out = self.input_layer(torch.cat([x_n, y_n, t_n], dim=1))
        for blk in self.res_blocks:
            out = blk(out)
        out = self.output_layer(out)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]


# ==========================================
# 2. 工具函数
# ==========================================
def to_ft(*arrays):
    """numpy 数组 → float32 tensor，列向量"""
    return [torch.tensor(a.ravel()[:, None], dtype=torch.float32, device=device)
            for a in arrays]

def scalar(val):
    """标量 → float32 tensor (1,1)"""
    return torch.tensor([[float(val)]], dtype=torch.float32, device=device)

def query_field(model, t_val, nx=400, ny=200,
                x_range=(-2, 14), y_range=(-4, 4)):
    """在网格上查询 u, v, p，同时返回涡量 omega"""
    x_arr = np.linspace(*x_range, nx)
    y_arr = np.linspace(*y_range, ny)
    X, Y  = np.meshgrid(x_arr, y_arr)

    Xf, Yf = to_ft(X, Y)
    Xf = Xf.requires_grad_(True)
    Yf = Yf.requires_grad_(True)
    Tf = torch.full_like(Xf, t_val)

    u, v, p = model(Xf, Yf, Tf)
    u_y = torch.autograd.grad(u.sum(), Yf, retain_graph=True)[0]
    v_x = torch.autograd.grad(v.sum(), Xf)[0]

    U = u.detach().cpu().numpy().reshape(ny, nx)
    V = v.detach().cpu().numpy().reshape(ny, nx)
    P = p.detach().cpu().numpy().reshape(ny, nx)
    W = (v_x - u_y).detach().cpu().numpy().reshape(ny, nx)

    # 圆柱内部置 NaN，避免污染色图
    for arr in (U, V, P, W):
        mask = (X**2 + Y**2) < R**2
        arr[mask] = np.nan

    return X, Y, U, V, P, W


# ==========================================
# 3. 图1：涡量场（t=18）
# ==========================================
def plot_vorticity(model, t_val=18.0):
    print(f"  绘制涡量场 t={t_val}...")
    X, Y, _, _, _, W = query_field(model, t_val)

    fig, ax = plt.subplots(figsize=(14, 5))
    lim = min(2.0, np.nanpercentile(np.abs(W), 98))
    cf  = ax.contourf(X, Y, W, levels=100, cmap='RdBu_r', vmin=-lim, vmax=lim)
    plt.colorbar(cf, ax=ax, label='Vorticity ω')
    ax.add_patch(plt.Circle((0, 0), R, color='k', zorder=5))
    ax.set_title(f'Vorticity field  t = {t_val}  (Re = {RE:.0f})')
    ax.set_xlabel('x / D');  ax.set_ylabel('y / D')
    ax.set_aspect('equal')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'vorticity_v6.png')
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"    保存 → {path}")


# ==========================================
# 4. 图2：速度场（t=18）
# ==========================================
def plot_velocity(model, t_val=18.0):
    print(f"  绘制速度场 t={t_val}...")
    X, Y, U, V, _, _ = query_field(model, t_val)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, data, label, cmap in zip(
            axes,
            [U, V],
            ['u (stream-wise)', 'v (cross-stream)'],
            ['RdYlBu_r', 'RdBu_r']):
        lim = np.nanpercentile(np.abs(data), 98)
        cf  = ax.contourf(X, Y, data, levels=80, cmap=cmap, vmin=-lim, vmax=lim)
        plt.colorbar(cf, ax=ax, label=label)
        ax.add_patch(plt.Circle((0, 0), R, color='k', zorder=5))
        ax.set_title(label);  ax.set_xlabel('x / D');  ax.set_ylabel('y / D')
        ax.set_aspect('equal')
    fig.suptitle(f'Velocity field  t = {t_val}  (Re = {RE:.0f})')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'velocity_v6.png')
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"    保存 → {path}")


# ==========================================
# 5. 图3：压力场（t=18）
# ==========================================
def plot_pressure(model, t_val=18.0):
    print(f"  绘制压力场 t={t_val}...")
    X, Y, _, _, P, _ = query_field(model, t_val)

    fig, ax = plt.subplots(figsize=(14, 5))
    lim = np.nanpercentile(np.abs(P), 98)
    cf  = ax.contourf(X, Y, P, levels=80, cmap='RdBu_r', vmin=-lim, vmax=lim)
    plt.colorbar(cf, ax=ax, label='Pressure p')
    ax.add_patch(plt.Circle((0, 0), R, color='k', zorder=5))
    ax.set_title(f'Pressure field  t = {t_val}  (Re = {RE:.0f})')
    ax.set_xlabel('x / D');  ax.set_ylabel('y / D')
    ax.set_aspect('equal')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'pressure_v6.png')
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"    保存 → {path}")


# ==========================================
# 6. 图4：探针时间序列
# ==========================================
def plot_probe(model):
    print("  绘制探针时间序列...")
    t_series = np.linspace(2, 18, 800)
    v_pts, u_pts = [], []

    with torch.no_grad():
        for ti in t_series:
            u_ti, v_ti, _ = model(scalar(2.0), scalar(0.5), scalar(ti))
            u_pts.append(u_ti.item())
            v_pts.append(v_ti.item())

    v_pts = np.array(v_pts)
    u_pts = np.array(u_pts)

    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    axes[0].plot(t_series, u_pts, lw=0.9, color='steelblue', label='u')
    axes[0].set_ylabel('u  at  (2, 0.5)');  axes[0].legend()
    axes[1].plot(t_series, v_pts, lw=0.9, color='tomato', label='v')
    axes[1].axhline(0, color='k', lw=0.4, ls='--')
    axes[1].set_ylabel('v  at  (2, 0.5)');  axes[1].set_xlabel('t')
    axes[1].legend()
    fig.suptitle('Probe signal at (x=2, y=0.5)')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'probe_v6.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"    保存 → {path}")
    return t_series, v_pts


# ==========================================
# 7. 图5：涡量时间快照
# ==========================================
def plot_snapshots(model, t_list=(6, 9, 12, 15, 18)):
    print("  绘制涡量快照序列...")
    fig = plt.figure(figsize=(16, 2.8 * len(t_list)))
    gs  = gridspec.GridSpec(len(t_list), 1, hspace=0.45)

    for i, t_val in enumerate(t_list):
        X, Y, _, _, _, W = query_field(model, t_val, nx=350, ny=150)
        ax  = fig.add_subplot(gs[i])
        lim = min(2.0, np.nanpercentile(np.abs(W), 98))
        cf  = ax.contourf(X, Y, W, levels=80, cmap='RdBu_r', vmin=-lim, vmax=lim)
        plt.colorbar(cf, ax=ax, shrink=0.85, pad=0.01)
        ax.add_patch(plt.Circle((0, 0), R, color='k', zorder=5))
        ax.set_title(f't = {t_val}',  fontsize=10)
        ax.set_xlabel('x / D');  ax.set_ylabel('y / D')
        ax.set_aspect('equal')

    fig.suptitle(f'Vorticity snapshots  Re = {RE:.0f}', fontsize=12, y=1.01)
    path = os.path.join(SAVE_DIR, 'vortex_snapshots_v6.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"    保存 → {path}")


# ==========================================
# 8. 量化指标计算
# ==========================================
def compute_Cd_Cl(model, t_val, N=1000):
    """
    积分圆柱表面压力 + 粘性应力，计算阻力系数 Cd 和升力系数 Cl。
    Cd = 2 * (Fd) / (rho * U^2 * D)，无量纲化后 rho=1, U=1, D=1
    """
    theta  = np.linspace(0, 2 * np.pi, N)
    nx_arr = np.cos(theta)     # 法向量 x 分量
    ny_arr = np.sin(theta)     # 法向量 y 分量

    xs = torch.tensor((R * nx_arr)[:, None], dtype=torch.float32, device=device).requires_grad_(True)
    ys = torch.tensor((R * ny_arr)[:, None], dtype=torch.float32, device=device).requires_grad_(True)
    ts = torch.full((N, 1), t_val, dtype=torch.float32, device=device)

    u_s, v_s, p_s = model(xs, ys, ts)

    # 速度梯度
    u_x = torch.autograd.grad(u_s.sum(), xs, retain_graph=True)[0]
    u_y = torch.autograd.grad(u_s.sum(), ys, retain_graph=True)[0]
    v_x = torch.autograd.grad(v_s.sum(), xs, retain_graph=True)[0]
    v_y = torch.autograd.grad(v_s.sum(), ys, retain_graph=True)[0]

    p_np  = p_s.detach().cpu().numpy().ravel()
    u_x_n = u_x.detach().cpu().numpy().ravel()
    u_y_n = u_y.detach().cpu().numpy().ravel()
    v_x_n = v_x.detach().cpu().numpy().ravel()
    v_y_n = v_y.detach().cpu().numpy().ravel()

    # 应力张量 σ_ij = -p δ_ij + ν (∂u_i/∂x_j + ∂u_j/∂x_i)
    # 面力 f_i = σ_ij n_j，对圆柱面积分
    # f_x = (-p + 2ν u_x) nx + ν(u_y + v_x) ny
    # f_y = ν(u_y + v_x) nx + (-p + 2ν v_y) ny
    f_x = (-p_np + 2*NU*u_x_n) * nx_arr + NU*(u_y_n + v_x_n) * ny_arr
    f_y =  NU*(u_y_n + v_x_n)  * nx_arr + (-p_np + 2*NU*v_y_n) * ny_arr

    # 对参数角积分（弧长微元 = R dθ）
    Fd = np.trapezoid(f_x, theta) * R
    Fl = np.trapezoid(f_y, theta) * R

    Cd = 2.0 * Fd   # 已无量纲化（rho=1, U=1, D=1）
    Cl = 2.0 * Fl
    return Cd, Cl


def compute_St(t_series, v_pts):
    """用探针 v(t) 信号的 FFT 估算 St"""
    # 只取后半段（t>8），避免瞬态干扰
    mask  = t_series > 8.0
    v_use = v_pts[mask]
    dt    = t_series[1] - t_series[0]

    yf = fft(v_use - np.mean(v_use))
    xf = fftfreq(len(v_use), dt)
    pos = xf > 0

    # 主频
    dominant_freq = xf[pos][np.argmax(np.abs(yf[:len(v_use)//2]))]
    St = dominant_freq * D / U_INF
    return St, dominant_freq


def find_separation_points(model, t_val, N=720):
    """
    在圆柱表面找分离点：壁面切向速度为零且由正变负的位置。
    分离点用流向速度的壁面法向梯度 (∂u/∂n = 0) 来定位更准确。
    这里用简化方法：找表面切向速度的零交叉点。
    返回分离角（相对于来流方向，0° = 前驻点，180° = 后驻点）
    """
    theta = np.linspace(0, 2 * np.pi, N)
    # 取圆柱外侧一小步处的速度，估算切向分量
    eps   = 0.02
    xp    = (R + eps) * np.cos(theta)
    yp    = (R + eps) * np.sin(theta)

    with torch.no_grad():
        Xp = torch.tensor(xp[:, None], dtype=torch.float32, device=device)
        Yp = torch.tensor(yp[:, None], dtype=torch.float32, device=device)
        Tp = torch.full_like(Xp, t_val)
        u_p, v_p, _ = model(Xp, Yp, Tp)

    u_np = u_p.cpu().numpy().ravel()
    v_np = v_p.cpu().numpy().ravel()

    # 切向速度 = u·(-sinθ) + v·cosθ
    v_tan = -u_np * np.sin(theta) + v_np * np.cos(theta)

    # 找符号变化（由正到负）
    sep_angles = []
    for i in range(len(v_tan) - 1):
        if v_tan[i] > 0 and v_tan[i+1] <= 0:
            # 线性插值精确位置
            frac = v_tan[i] / (v_tan[i] - v_tan[i+1])
            angle_rad = theta[i] + frac * (theta[i+1] - theta[i])
            angle_deg = np.degrees(angle_rad)
            sep_angles.append(angle_deg)

    return sep_angles


# ==========================================
# 9. 生成完整报告
# ==========================================
def run_full_analysis(model):
    print("\n" + "="*50)
    print("  开始完整后处理分析")
    print("="*50)

    # 图表
    plot_vorticity(model)
    plot_velocity(model)
    plot_pressure(model)
    t_series, v_pts = plot_probe(model)
    plot_snapshots(model)

    # 指标
    print("\n  计算量化指标...")
    t_eval = 18.0

    Cd, Cl     = compute_Cd_Cl(model, t_eval)
    St, f_dom  = compute_St(t_series, v_pts)
    sep_angles = find_separation_points(model, t_eval)

    # 多时刻 Cd/Cl 均值（t=14~18 取 5 个点做平均，减小随机误差）
    Cd_list, Cl_list = [], []
    for ti in np.linspace(14, 18, 5):
        cd_i, cl_i = compute_Cd_Cl(model, ti)
        Cd_list.append(cd_i);  Cl_list.append(cl_i)
    Cd_mean = float(np.mean(Cd_list))
    Cl_rms  = float(np.sqrt(np.mean(np.array(Cl_list)**2)))
    probe_vmax = float(np.max(np.abs(v_pts[t_series > 8])))

    # 打印
    print(f"\n{'─'*46}")
    print(f"  指标               计算值        期望范围")
    print(f"{'─'*46}")
    print(f"  Cd (t=18)        {abs(Cd):>8.4f}       1.0 ~ 1.4")
    print(f"  Cd (均值 t14-18) {abs(Cd_mean):>8.4f}       1.0 ~ 1.4")
    print(f"  Cl_rms           {Cl_rms:>8.4f}       0.1 ~ 0.5")
    print(f"  St               {St:>8.4f}       0.16 ~ 0.20")
    print(f"  主频 f           {f_dom:>8.4f}  Hz")
    print(f"  探针 v_max       {probe_vmax:>8.4f}       > 0.1 = 有涡街")
    if sep_angles:
        for i, ang in enumerate(sep_angles[:2]):
            label = "上侧" if i == 0 else "下侧"
            print(f"  分离角 ({label})   {ang:>8.2f}°      ~80°~120°")
    else:
        print(f"  分离角            未检测到       —")
    print(f"{'─'*46}")

    # 保存报告
    report = []
    report.append("V6 后处理报告")
    report.append("=" * 46)
    report.append(f"Cd (t=18)              = {abs(Cd):.4f}   (期望 1.0~1.4)")
    report.append(f"Cd mean (t=14~18)      = {abs(Cd_mean):.4f}   (期望 1.0~1.4)")
    report.append(f"Cl_rms (t=14~18)       = {Cl_rms:.4f}   (期望 0.1~0.5)")
    report.append(f"Strouhal Number St     = {St:.4f}   (期望 0.16~0.20)")
    report.append(f"Dominant frequency f   = {f_dom:.4f} Hz")
    report.append(f"Probe v_max (t>8)      = {probe_vmax:.4f}   (>0.1 = 涡街)")
    if sep_angles:
        for i, ang in enumerate(sep_angles[:2]):
            label = "upper" if i == 0 else "lower"
            report.append(f"Separation angle ({label}) = {ang:.2f} deg  (ref ~80~120)")
    else:
        report.append("Separation angle       = not detected")

    rpath = os.path.join(SAVE_DIR, "report_v6.txt")
    with open(rpath, "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"\n  完整报告已保存 → {rpath}")
    print("\n>>> 后处理完成 ✓")


# ==========================================
# 10. 入口
# ==========================================
if __name__ == "__main__":
    print(f"加载模型：{MODEL_PATH}")
    model = CylinderPINN_v6().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.set_t_scale(18.0)
    model.eval()
    print(f"模型加载成功，设备：{device}")

    run_full_analysis(model)
