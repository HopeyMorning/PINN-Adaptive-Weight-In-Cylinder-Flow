"""
PINN 求解一维扩散方程（热方程）

方程：∂u/∂t = α ∂²u/∂x²

算例设置：
    x ∈ [0, 1]，t ∈ [0, 1]
    α = 0.1（热扩散系数）

边界条件（Dirichlet 硬约束）：
    u(0, t) = 0
    u(1, t) = 0

初始条件：
    u(x, 0) = sin(πx)

解析解（用于验证）：
    u(x, t) = exp(-α π² t) · sin(πx)

吸取圆柱流经验：
    1. PDE 损失权重绝对主导（W_PDE >> W_BC, W_IC）
    2. 所有边界用 Dirichlet 硬约束，不留自由度
    3. 单网络全时域，无时间步进
    4. 训练完直接和解析解对比，L2 误差量化精度
    5. 采样密度在梯度大的区域（t≈0 处）加密
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

# ══════════════════════════════════════════
# 0. 全局设置
# ══════════════════════════════════════════
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/autodl-tmp/PINN_Study/diffusion"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f">>> PINN 扩散方程 | 设备: {device}")

ALPHA = 0.1      # 热扩散系数
X_MIN, X_MAX = 0.0, 1.0
T_MIN, T_MAX = 0.0, 1.0

# 权重（经验：PDE 绝对主导，其他约束服从物理）
W_PDE  = 1.0    # PDE 残差（基准）
W_IC   = 10.0   # 初始条件（t=0，物理起点，要强）
W_BC   = 10.0   # 边界条件（x=0 和 x=1 的 Dirichlet）
# 注意：扩散方程是线性的，权重敏感性远低于 NS 方程
# 这里 W_IC=W_BC=10 就完全够用

# ══════════════════════════════════════════
# 1. 解析解（验证用）
# ══════════════════════════════════════════
def u_exact(x, t):
    """u(x,t) = exp(-α π² t) · sin(πx)"""
    return np.exp(-ALPHA * np.pi**2 * t) * np.sin(np.pi * x)

# ══════════════════════════════════════════
# 2. 网络架构
#    1D 扩散比 NS 简单得多，4 层 64 宽足够
#    输入 (x, t) → 输出 u
# ══════════════════════════════════════════
class DiffusionPINN(nn.Module):
    def __init__(self, hidden=64, n_layers=4):
        super().__init__()
        # 输入层
        layers = [nn.Linear(2, hidden), nn.Tanh()]
        # 隐藏层
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        # 输出层
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=5/3)
            nn.init.zeros_(m.bias)

    def forward(self, x, t):
        # 归一化到 [-1, 1]
        xn = 2*(x - X_MIN)/(X_MAX - X_MIN) - 1
        tn = 2*(t - T_MIN)/(T_MAX - T_MIN) - 1
        return self.net(torch.cat([xn, tn], dim=1))

# ══════════════════════════════════════════
# 3. PDE 残差
#    ∂u/∂t - α ∂²u/∂x² = 0
# ══════════════════════════════════════════
def pde_residual(model, x, t):
    x = x.requires_grad_(True)
    t = t.requires_grad_(True)
    u = model(x, t)

    # 一阶导
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u.sum(), x, create_graph=True, retain_graph=True)[0]
    # 二阶导
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True, retain_graph=True)[0]

    residual = u_t - ALPHA * u_xx
    return torch.mean(residual**2)

# ══════════════════════════════════════════
# 4. 采样策略
#    经验：t≈0 附近初始条件变化剧烈，加密采样
# ══════════════════════════════════════════
def sample_pde(N=10000):
    """PDE 点：内部随机采样 + t≈0 附近加密"""
    # 均匀采样 70%
    N_uniform = int(0.7 * N)
    x_u = torch.rand(N_uniform, 1) * (X_MAX - X_MIN) + X_MIN
    t_u = torch.rand(N_uniform, 1) * (T_MAX - T_MIN) + T_MIN

    # t≈0 附近加密 30%（初始条件附近梯度最大）
    N_early = N - N_uniform
    x_e = torch.rand(N_early, 1) * (X_MAX - X_MIN) + X_MIN
    t_e = torch.rand(N_early, 1) * 0.1  # t ∈ [0, 0.1]

    x = torch.cat([x_u, x_e])
    t = torch.cat([t_u, t_e])
    return x, t


def sample_ic(N=2000):
    """初始条件点：t=0，u = sin(πx)"""
    x = torch.rand(N, 1) * (X_MAX - X_MIN) + X_MIN
    t = torch.zeros(N, 1)
    u_ref = torch.sin(np.pi * x)  # 解析初始条件
    return x, t, u_ref


def sample_bc(N=2000):
    """边界条件点：x=0 和 x=1，u=0"""
    t_left  = torch.rand(N, 1) * (T_MAX - T_MIN) + T_MIN
    t_right = torch.rand(N, 1) * (T_MAX - T_MIN) + T_MIN
    x_left  = torch.zeros(N, 1)
    x_right = torch.ones(N, 1)
    return x_left, t_left, x_right, t_right

# ══════════════════════════════════════════
# 5. 训练
# ══════════════════════════════════════════
def train():
    model = DiffusionPINN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5000, gamma=0.5)

    # 预先生成 IC 数据（固定，不每步重采样）
    x_ic, t_ic, u_ic = sample_ic()
    x_ic, t_ic, u_ic = x_ic.to(device), t_ic.to(device), u_ic.to(device)

    EPOCHS = 20000
    loss_history = []

    for epoch in range(EPOCHS):
        opt.zero_grad()

        # PDE 损失
        x_p, t_p = sample_pde()
        x_p, t_p = x_p.to(device), t_p.to(device)
        l_pde = pde_residual(model, x_p, t_p)

        # IC 损失：u(x,0) = sin(πx)
        u_pred_ic = model(x_ic, t_ic)
        l_ic = torch.mean((u_pred_ic - u_ic)**2)

        # BC 损失：u(0,t)=0, u(1,t)=0
        x_l, t_l, x_r, t_r = sample_bc()
        x_l, t_l = x_l.to(device), t_l.to(device)
        x_r, t_r = x_r.to(device), t_r.to(device)
        u_left  = model(x_l, t_l)
        u_right = model(x_r, t_r)
        l_bc = torch.mean(u_left**2) + torch.mean(u_right**2)

        # 总损失
        loss = W_PDE * l_pde + W_IC * l_ic + W_BC * l_bc

        loss.backward()
        opt.step()
        sch.step()

        loss_history.append(loss.item())

        if epoch % 2000 == 0:
            print(f"  ep{epoch:6d} | loss={loss.item():.3e} "
                  f"| pde={l_pde.item():.3e} "
                  f"| ic={l_ic.item():.3e} "
                  f"| bc={l_bc.item():.3e}")

    # 保存
    path = os.path.join(SAVE_DIR, "diffusion_pinn.pth")
    torch.save(model.state_dict(), path)
    print(f"  模型保存 → {path}")

    # 保存 loss 曲线
    plt.figure(figsize=(8, 3))
    plt.semilogy(loss_history)
    plt.xlabel('Epoch'); plt.ylabel('Loss (log)')
    plt.title('Training Loss')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'loss_curve.png'), dpi=200)
    plt.close()

    return model

# ══════════════════════════════════════════
# 6. 后处理：和解析解对比
# ══════════════════════════════════════════
def run_analysis(model):
    model.eval()
    print("\n" + "="*50)
    print("  后处理：PINN vs 解析解")
    print("="*50)

    # 生成网格
    Nx, Nt = 200, 200
    x_arr = np.linspace(X_MIN, X_MAX, Nx)
    t_arr = np.linspace(T_MIN, T_MAX, Nt)
    X, T  = np.meshgrid(x_arr, t_arr)

    # PINN 预测
    Xf = torch.tensor(X.ravel()[:, None], dtype=torch.float32, device=device)
    Tf = torch.tensor(T.ravel()[:, None], dtype=torch.float32, device=device)
    with torch.no_grad():
        U_pred = model(Xf, Tf).cpu().numpy().reshape(Nt, Nx)

    # 解析解
    U_exact = u_exact(X, T)

    # L2 相对误差
    l2_error = np.sqrt(np.mean((U_pred - U_exact)**2)) / np.sqrt(np.mean(U_exact**2))
    print(f"  L2 相对误差: {l2_error:.6f}  (< 0.01 = 优秀，< 0.001 = 极好)")

    # ── 图1：解析解 vs PINN 对比（时空热图）──
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    vmin = U_exact.min(); vmax = U_exact.max()

    im0 = axes[0].contourf(X, T, U_exact, levels=50, cmap='hot_r', vmin=vmin, vmax=vmax)
    plt.colorbar(im0, ax=axes[0]); axes[0].set_title('解析解')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('t')

    im1 = axes[1].contourf(X, T, U_pred, levels=50, cmap='hot_r', vmin=vmin, vmax=vmax)
    plt.colorbar(im1, ax=axes[1]); axes[1].set_title('PINN 预测')
    axes[1].set_xlabel('x'); axes[1].set_ylabel('t')

    err = np.abs(U_pred - U_exact)
    im2 = axes[2].contourf(X, T, err, levels=50, cmap='Blues')
    plt.colorbar(im2, ax=axes[2]); axes[2].set_title(f'绝对误差  (L2={l2_error:.4f})')
    axes[2].set_xlabel('x'); axes[2].set_ylabel('t')

    fig.suptitle('PINN vs 解析解  —  1D 扩散方程  α=0.1', fontsize=13)
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'comparison.png')
    fig.savefig(path, dpi=300); plt.close(fig)
    print(f"  对比图 → {path}")

    # ── 图2：几个时刻的截面对比 ──
    t_snapshots = [0.0, 0.2, 0.5, 1.0]
    fig, axes = plt.subplots(1, len(t_snapshots), figsize=(14, 3.5))

    for ax, t_val in zip(axes, t_snapshots):
        # 解析解
        u_an = u_exact(x_arr, t_val)
        # PINN
        xq = torch.tensor(x_arr[:, None], dtype=torch.float32, device=device)
        tq = torch.full_like(xq, t_val)
        with torch.no_grad():
            u_pn = model(xq, tq).cpu().numpy().ravel()

        ax.plot(x_arr, u_an, 'k-',  lw=2,   label='解析解')
        ax.plot(x_arr, u_pn, 'r--', lw=1.5, label='PINN')
        ax.set_title(f't = {t_val}')
        ax.set_xlabel('x'); ax.set_ylabel('u')
        ax.legend(fontsize=8)
        ax.set_ylim(-0.1, 1.1)

    fig.suptitle('各时刻截面对比  (黑=解析解，红=PINN)', fontsize=12)
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'snapshots.png')
    fig.savefig(path, dpi=300); plt.close(fig)
    print(f"  截面图 → {path}")

    # ── 报告 ──
    lines = [
        "PINN 扩散方程结果报告",
        "="*40,
        f"方程：∂u/∂t = α ∂²u/∂x²  (α={ALPHA})",
        f"域：x∈[0,1], t∈[0,1]",
        f"IC：u(x,0) = sin(πx)",
        f"BC：u(0,t) = u(1,t) = 0",
        "",
        f"L2 相对误差 = {l2_error:.6f}",
        "  < 0.01  → 优秀",
        "  < 0.001 → 极好",
        "  < 1e-4  → 出版级",
    ]
    for l in lines: print(" ", l)
    rpath = os.path.join(SAVE_DIR, 'report.txt')
    with open(rpath, 'w') as f: f.write("\n".join(lines) + "\n")
    print(f"\n  报告 → {rpath}")
    print(">>> 完毕 ✓")

# ══════════════════════════════════════════
# 7. 入口
# ══════════════════════════════════════════
if __name__ == "__main__":
    import sys
    if "--analysis" in sys.argv:
        print(">>> 仅后处理，加载模型...")
        model = DiffusionPINN().to(device)
        model.load_state_dict(torch.load(
            os.path.join(SAVE_DIR, "diffusion_pinn.pth"),
            map_location=device))
        model.eval()
    else:
        model = train()

    run_analysis(model)
