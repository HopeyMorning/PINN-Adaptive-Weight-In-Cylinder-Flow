"""
ReLoBRaLo pth 扩展域涡旋图预测
用训练好的模型推断到比训练数据更大的范围，展示近尾流结构
不需要GPU，不需要数据文件，本地CPU运行
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

# ── 配置 ─────────────────────────────────────────────────────────────────────
PTH_PATH = r"c:\Users\lenovo\Downloads\PINN\adaptive_weight_ReLoBRaLo_v1\cfdbench_adaptive_ReLoBRaLo.pth"
SAVE_DIR = r"c:\Users\lenovo\Downloads\PINN\adaptive_weight_ReLoBRaLo_v1\predict_vorticity"
os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device('cpu')

# 物理常数
RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
# 训练时的域（模型归一化用）
X_MIN_TRAIN, X_MAX_TRAIN = -0.06, 0.16
Y_MIN_TRAIN, Y_MAX_TRAIN = -0.06, 0.06
T_MAX = 6.19
# 实际圆柱半径（CFDBench坐标系）
R_ACTUAL = 0.025

# ── 网络定义 ─────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.l1 = nn.Linear(h, h)
        self.l2 = nn.Linear(h, h)
        self.act = nn.Tanh()
    def forward(self, x):
        return x + self.act(self.l2(self.act(self.l1(x))))

class CylinderPINN(nn.Module):
    def __init__(self, n_blocks=8, hidden=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(3, hidden), nn.Tanh())
        self.res = nn.ModuleList([ResBlock(hidden) for _ in range(n_blocks)])
        self.out = nn.Linear(hidden, 3)
        self.x_min = self.x_max = 0.0
        self.y_min = self.y_max = 0.0
        self.t_max = 1.0
    def set_domain(self, x_min, x_max, y_min, y_max, t_max):
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        self.t_max = t_max
    def forward(self, x, y, t):
        xn = 2*(x - self.x_min)/(self.x_max - self.x_min + 1e-8) - 1
        yn = 2*(y - self.y_min)/(self.y_max - self.y_min + 1e-8) - 1
        tn = 2*t / (self.t_max + 1e-8) - 1
        h  = self.inp(torch.cat([xn, yn, tn], dim=1))
        for blk in self.res: h = blk(h)
        o = self.out(h)
        return o[:,0:1], o[:,1:2], o[:,2:3]

# ── 加载模型 ─────────────────────────────────────────────────────────────────
model = CylinderPINN().to(device)
model.load_state_dict(torch.load(PTH_PATH, map_location=device))
model.set_domain(X_MIN_TRAIN, X_MAX_TRAIN, Y_MIN_TRAIN, Y_MAX_TRAIN, T_MAX)
model.eval()
print(f"模型加载成功 | 参数量: {sum(p.numel() for p in model.parameters()):,}")

# ── 扩展域场查询 ──────────────────────────────────────────────────────────────
def query_extended(t_val, xr, yr, nx=400, ny=200):
    xa = np.linspace(*xr, nx)
    ya = np.linspace(*yr, ny)
    X, Y = np.meshgrid(xa, ya)
    Xf = torch.tensor(X.ravel()[:,None], dtype=torch.float32, requires_grad=True)
    Yf = torch.tensor(Y.ravel()[:,None], dtype=torch.float32, requires_grad=True)
    Tf = torch.full_like(Xf, float(t_val))
    u, v, p = model(Xf, Yf, Tf)
    uy = torch.autograd.grad(u.sum(), Yf, retain_graph=True)[0]
    vx = torch.autograd.grad(v.sum(), Xf)[0]
    U = u.detach().numpy().reshape(ny, nx)
    V = v.detach().numpy().reshape(ny, nx)
    P = p.detach().numpy().reshape(ny, nx)
    W = (vx - uy).detach().numpy().reshape(ny, nx)
    # 用实际圆柱半径mask
    mask = (X**2 + Y**2) < R_ACTUAL**2
    for arr in (U, V, P, W): arr[mask] = np.nan
    return X, Y, U, V, P, W

# ── 图1：单时刻扩展域涡量图 ───────────────────────────────────────────────────
# 扩展到训练域的2倍范围，观察近尾流
XR = (-0.08, 0.35)   # 向右扩展到0.35（尾流方向）
YR = (-0.10, 0.10)

print(f"\n生成扩展域涡量图 x={XR} y={YR}...")
t_plot = T_MAX  # 用最后时刻
X, Y, U, V, P, W = query_extended(t_plot, XR, YR)

lim = np.nanpercentile(np.abs(W), 98)
print(f"涡量范围: [{np.nanmin(W):.3e}, {np.nanmax(W):.3e}]  lim={lim:.3e}")

fig, ax = plt.subplots(figsize=(14, 5))
cf = ax.contourf(X, Y, W, levels=100, cmap='RdBu_r', vmin=-lim, vmax=lim)
plt.colorbar(cf, ax=ax, label='Vorticity ω')
ax.add_patch(plt.Circle((0, 0), R_ACTUAL, color='k', zorder=5))
# 标注训练数据覆盖范围
rect = plt.Rectangle((X_MIN_TRAIN, Y_MIN_TRAIN),
                      X_MAX_TRAIN - X_MIN_TRAIN,
                      Y_MAX_TRAIN - Y_MIN_TRAIN,
                      fill=False, edgecolor='lime', lw=1.5,
                      linestyle='--', label='Training data domain')
ax.add_patch(rect)
ax.set_title(f'Vorticity (Extended Domain)  t={t_plot:.2f}s  Re={RE:.0f}  (ReLoBRaLo PINN)')
ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
ax.legend(loc='upper right', fontsize=9)
fig.tight_layout()
path = os.path.join(SAVE_DIR, 'vorticity_extended.png')
fig.savefig(path, dpi=250); plt.close(fig)
print(f"  → {path}")

# ── 图2：多时刻涡量快照（观察时间演化）────────────────────────────────────────
t_snapshots = [T_MAX * 0.4, T_MAX * 0.6, T_MAX * 0.8, T_MAX]
fig, axes = plt.subplots(len(t_snapshots), 1, figsize=(14, 4*len(t_snapshots)))
for ax, t_val in zip(axes, t_snapshots):
    print(f"  计算 t={t_val:.2f}s...")
    X, Y, _, _, _, W = query_extended(t_val, XR, YR)
    lim = np.nanpercentile(np.abs(W), 98)
    cf = ax.contourf(X, Y, W, levels=80, cmap='RdBu_r', vmin=-lim, vmax=lim)
    plt.colorbar(cf, ax=ax, label='ω')
    ax.add_patch(plt.Circle((0, 0), R_ACTUAL, color='k', zorder=5))
    rect = plt.Rectangle((X_MIN_TRAIN, Y_MIN_TRAIN),
                          X_MAX_TRAIN - X_MIN_TRAIN,
                          Y_MAX_TRAIN - Y_MIN_TRAIN,
                          fill=False, edgecolor='lime', lw=1.2, linestyle='--')
    ax.add_patch(rect)
    ax.set_title(f't = {t_val:.2f} s')
    ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
fig.suptitle('Vorticity Snapshots (Extended Domain) — ReLoBRaLo PINN', fontsize=13)
fig.tight_layout()
path = os.path.join(SAVE_DIR, 'vorticity_snapshots.png')
fig.savefig(path, dpi=200); plt.close(fig)
print(f"  → {path}")

# ── 图3：速度场流线图 ─────────────────────────────────────────────────────────
print("  生成流线图...")
X, Y, U, V, P, W = query_extended(T_MAX, XR, YR, nx=80, ny=40)
fig, ax = plt.subplots(figsize=(14, 5))
speed = np.sqrt(np.nan_to_num(U)**2 + np.nan_to_num(V)**2)
cf = ax.contourf(X, Y, speed, levels=50, cmap='viridis')
plt.colorbar(cf, ax=ax, label='|u| velocity')
ax.streamplot(X, Y, np.nan_to_num(U), np.nan_to_num(V),
              color='white', linewidth=0.6, density=1.5, arrowsize=0.8)
ax.add_patch(plt.Circle((0, 0), R_ACTUAL, color='gray', zorder=5))
ax.set_title(f'Velocity Streamlines  t={T_MAX:.2f}s  (ReLoBRaLo PINN)')
ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
fig.tight_layout()
path = os.path.join(SAVE_DIR, 'streamlines.png')
fig.savefig(path, dpi=250); plt.close(fig)
print(f"  → {path}")

print("\n>>> 预测涡旋图全部完成 ✓")
print(f"    结果保存在: {SAVE_DIR}")
