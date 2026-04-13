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
print(f">>> 实验启动 (V6) | 设备: {device} | 任务: Re=100")

SAVE_DIR = "/root/autodl-tmp/PINN_Study"
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SAVE_DIR, "pinn_cylinder_v6.pth")

# ==========================================
# 1. 物理参数
# ==========================================
RE    = 100.0
NU    = 1.0 / RE
U_INF = 1.0
D     = 1.0
R     = D / 2.0

X_MIN, X_MAX = -10.0, 20.0
Y_MIN, Y_MAX = -10.0, 10.0

# ==========================================
# 2. 网络架构（与 V5 相同，保留 set_t_scale）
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
        self.t_scale = 20.0

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=5/3)
            nn.init.zeros_(m.bias)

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
# 3. 物理残差
# ==========================================
def compute_pde_loss(model, x, y, t):
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    t = t.requires_grad_(True)
    u, v, p = model(x, y, t)

    def g(val, wrt):
        return torch.autograd.grad(val.sum(), wrt, create_graph=True, retain_graph=True)[0]

    u_x, u_y, u_t = g(u, x), g(u, y), g(u, t)
    v_x, v_y, v_t = g(v, x), g(v, y), g(v, t)
    p_x, p_y      = g(p, x), g(p, y)
    u_xx, u_yy    = g(u_x, x), g(u_y, y)
    v_xx, v_yy    = g(v_x, x), g(v_y, y)

    loss_cont = torch.mean((u_x + v_y) ** 2)
    eq_u = u_t + u * u_x + v * u_y + p_x - NU * (u_xx + u_yy)
    eq_v = v_t + u * v_x + v * v_y + p_y - NU * (v_xx + v_yy)
    loss_ns = torch.mean(eq_u ** 2 + eq_v ** 2)

    return loss_cont, loss_ns


# ==========================================
# 4. 采样（与 V5 相同）
# ==========================================
def sample_data(t_current, N_pde=30000, N_bc=8000):

    N_near = int(0.7 * N_pde)
    N_far  = N_pde - N_near

    x_near = torch.rand(N_near, 1) * 10.0 - 2.0
    y_near = torch.rand(N_near, 1) *  6.0 - 3.0
    t_near = torch.rand(N_near, 1) * t_current

    x_far  = torch.rand(N_far, 1) * (X_MAX - X_MIN) + X_MIN
    y_far  = torch.rand(N_far, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_far  = torch.rand(N_far, 1) * t_current

    x_p = torch.cat([x_near, x_far])
    y_p = torch.cat([y_near, y_far])
    t_p = torch.cat([t_near, t_far])

    mask = (x_p ** 2 + y_p ** 2) > (R + 0.1) ** 2
    x_p, y_p, t_p = x_p[mask].view(-1, 1), y_p[mask].view(-1, 1), t_p[mask].view(-1, 1)

    while len(x_p) < 25000:
        xs = torch.rand(5000, 1) * 10.0 - 2.0
        ys = torch.rand(5000, 1) *  6.0 - 3.0
        ts = torch.rand(5000, 1) * t_current
        m  = (xs ** 2 + ys ** 2) > (R + 0.1) ** 2
        x_p = torch.cat([x_p, xs[m].view(-1, 1)])
        y_p = torch.cat([y_p, ys[m].view(-1, 1)])
        t_p = torch.cat([t_p, ts[m].view(-1, 1)])

    x_ic = torch.rand(N_bc, 1) * (X_MAX - X_MIN) + X_MIN
    y_ic = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_ic = torch.zeros(N_bc, 1)
    u_ic_tgt = torch.ones_like(x_ic) * U_INF
    v_ic_tgt = 0.5 * torch.exp(-((x_ic - 0.5) ** 2 + (y_ic - 0.3) ** 2) / 0.2)
    p_ic_tgt = torch.zeros_like(x_ic)

    def t_rnd():
        return torch.rand(N_bc, 1) * t_current

    x_in  = torch.full((N_bc, 1), X_MIN)
    y_in  = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_in  = t_rnd()

    x_out = torch.full((N_bc, 1), X_MAX)
    y_out = torch.rand(N_bc, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_out = t_rnd()

    x_tb  = torch.rand(N_bc, 1) * (X_MAX - X_MIN) + X_MIN
    y_tb  = torch.cat([torch.full((N_bc // 2, 1), Y_MAX),
                       torch.full((N_bc // 2, 1), Y_MIN)])
    t_tb  = t_rnd()

    theta  = torch.linspace(0, 2 * np.pi, N_bc)[:, None]
    x_wall = R * torch.cos(theta)
    y_wall = R * torch.sin(theta)
    t_wall = t_rnd()

    return (
        (x_p, y_p, t_p),
        (x_ic, y_ic, t_ic, u_ic_tgt, v_ic_tgt, p_ic_tgt),
        (x_in,  y_in,  t_in),
        (x_out, y_out, t_out),
        (x_tb,  y_tb,  t_tb),
        (x_wall, y_wall, t_wall),
    )


# ==========================================
# 5. 训练
#
# V6 核心修复：固定物理权重，不再动态平衡
#
# V5 的 GradNorm/loss-magnitude 平衡方案在 PDE 残差收敛到 1e-9 后
# 会让 w_phys 爆炸到 1e9，把所有 BC 权重压成零，
# 导致 wall loss 失控上涨。
#
# 解决方案：直接用固定权重，把每项损失的期望量级对齐到同一数量级。
# 各项权重的设计逻辑：
#   W_NS   = 1.0   —— NS 方程是核心，基准权重 1
#   W_CONT = 10.0  —— 连续性方程通常比 NS 小一个量级，补偿
#   W_WALL = 500.0 —— 壁面无滑移是硬物理，必须强制满足，高权重
#   W_IN   = 100.0 —— 入口 BC 次于壁面
#   W_IC   = 50.0  —— IC 在时间步进中逐渐退居次要位置
#   W_OUT  = 10.0  —— 出口自由流出，弱约束
#   W_TB   = 10.0  —— 上下边界，弱约束
#   W_GAUGE = 1.0  —— 压力参考点，只需单点固定
# ==========================================
W_NS    = 1.0
W_CONT  = 10.0
W_WALL  = 500.0
W_IN    = 100.0
W_IC    = 50.0
W_OUT   = 10.0
W_TB    = 10.0
W_GAUGE = 1.0


def train():
    model = CylinderPINN_v6().to(device)

    TIME_WINDOWS = [2.0, 4.0, 6.0, 9.0, 13.0, 18.0]

    for win_idx, win_end in enumerate(TIME_WINDOWS):
        print(f"\n>>> 窗口 {win_idx+1}/{len(TIME_WINDOWS)}: t ∈ [0, {win_end}]")
        model.set_t_scale(win_end)

        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=4000, T_mult=1, eta_min=1e-6
        )

        for epoch in range(8000):
            optimizer.zero_grad()

            pde, ic, inlet, out, tb, wall = sample_data(win_end)

            pde_d   = [d.to(device) for d in pde]
            ic_d    = [d.to(device) for d in ic]
            inlet_d = [d.to(device) for d in inlet]
            wall_d  = [d.to(device) for d in wall]
            out_d   = [d.to(device).requires_grad_(True) if i == 0 else d.to(device)
                       for i, d in enumerate(out)]
            tb_d    = [d.to(device).requires_grad_(True) if i == 1 else d.to(device)
                       for i, d in enumerate(tb)]

            # PDE
            l_cont, l_ns = compute_pde_loss(model, *pde_d)

            # IC
            x_ic_d, y_ic_d, t_ic_d, u_ict, v_ict, p_ict = ic_d
            u_ic, v_ic, p_ic = model(x_ic_d, y_ic_d, t_ic_d)
            l_ic = (torch.mean((u_ic - u_ict) ** 2)
                    + 10.0 * torch.mean((v_ic - v_ict) ** 2)
                    + torch.mean((p_ic - p_ict) ** 2))

            # 入口
            u_in, v_in, _ = model(*inlet_d)
            l_in = torch.mean((u_in - U_INF) ** 2 + v_in ** 2)

            # 壁面
            u_w, v_w, _ = model(*wall_d)
            l_wall = torch.mean(u_w ** 2 + v_w ** 2)

            # 出口
            u_o, v_o, _ = model(*out_d)
            u_x_o = torch.autograd.grad(u_o.sum(), out_d[0], create_graph=True)[0]
            v_x_o = torch.autograd.grad(v_o.sum(), out_d[0], create_graph=True)[0]
            l_out = torch.mean(u_x_o ** 2 + v_x_o ** 2)

            # 上下边界
            u_tb, v_tb, _ = model(*tb_d)
            u_y_tb = torch.autograd.grad(u_tb.sum(), tb_d[1], create_graph=True)[0]
            l_tb = torch.mean(u_y_tb ** 2 + v_tb ** 2)

            # 压力 gauge
            x_ref = torch.tensor([[-10.0]], device=device)
            y_ref = torch.tensor([[  0.0]], device=device)
            t_ref = torch.tensor([[  0.0]], device=device)
            _, _, p_ref = model(x_ref, y_ref, t_ref)
            l_gauge = p_ref ** 2

            # 固定权重总损失
            loss = (W_NS    * l_ns
                  + W_CONT  * l_cont
                  + W_WALL  * l_wall
                  + W_IN    * l_in
                  + W_IC    * l_ic
                  + W_OUT   * l_out
                  + W_TB    * l_tb
                  + W_GAUGE * l_gauge)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if epoch % 1000 == 0:
                print(f"  epoch {epoch:4d} | total={loss.item():.3e} "
                      f"| ns={l_ns.item():.3e} | cont={l_cont.item():.3e} "
                      f"| wall={l_wall.item():.3e} | in={l_in.item():.3e} "
                      f"| ic={l_ic.item():.3e}")

    # L-BFGS 精细打磨
    print("\n>>> 阶段 2: L-BFGS 精细打磨 (t ∈ [0, 18])...")
    model.set_t_scale(18.0)

    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(), max_iter=2000,
        history_size=50, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        pde, ic, inlet, out, tb, wall = sample_data(18.0)

        pde_d   = [d.to(device) for d in pde]
        ic_d    = [d.to(device) for d in ic]
        inlet_d = [d.to(device) for d in inlet]
        wall_d  = [d.to(device) for d in wall]
        out_d   = [d.to(device).requires_grad_(True) if i == 0 else d.to(device)
                   for i, d in enumerate(out)]
        tb_d    = [d.to(device).requires_grad_(True) if i == 1 else d.to(device)
                   for i, d in enumerate(tb)]

        l_cont, l_ns = compute_pde_loss(model, *pde_d)

        x_ic_d, y_ic_d, t_ic_d, u_ict, v_ict, p_ict = ic_d
        u_ic, v_ic, p_ic = model(x_ic_d, y_ic_d, t_ic_d)
        l_ic = (torch.mean((u_ic - u_ict) ** 2)
                + 10.0 * torch.mean((v_ic - v_ict) ** 2)
                + torch.mean((p_ic - p_ict) ** 2))

        u_in, v_in, _ = model(*inlet_d)
        l_in = torch.mean((u_in - U_INF) ** 2 + v_in ** 2)

        u_w, v_w, _ = model(*wall_d)
        l_wall = torch.mean(u_w ** 2 + v_w ** 2)

        u_o, v_o, _ = model(*out_d)
        u_x_o = torch.autograd.grad(u_o.sum(), out_d[0], create_graph=True)[0]
        v_x_o = torch.autograd.grad(v_o.sum(), out_d[0], create_graph=True)[0]
        l_out = torch.mean(u_x_o ** 2 + v_x_o ** 2)

        u_tb, v_tb, _ = model(*tb_d)
        u_y_tb = torch.autograd.grad(u_tb.sum(), tb_d[1], create_graph=True)[0]
        l_tb = torch.mean(u_y_tb ** 2 + v_tb ** 2)

        x_ref = torch.tensor([[-10.0]], device=device)
        y_ref = torch.tensor([[  0.0]], device=device)
        t_ref = torch.tensor([[  0.0]], device=device)
        _, _, p_ref = model(x_ref, y_ref, t_ref)
        l_gauge = p_ref ** 2

        loss = (W_NS    * l_ns
              + W_CONT  * l_cont
              + W_WALL  * l_wall
              + W_IN    * l_in
              + W_IC    * l_ic
              + W_OUT   * l_out
              + W_TB    * l_tb
              + W_GAUGE * l_gauge)
        loss.backward()
        return loss

    optimizer_lbfgs.step(closure)

    torch.save(model.state_dict(), MODEL_PATH)
    print(f">>> 模型已保存至 {MODEL_PATH}")
    return model


# ==========================================
# 6. 后处理与物理验证
# ==========================================
def run_analysis(model):
    model.eval()
    model.set_t_scale(18.0)
    t_fixed = 18.0
    print(f"\n>>> 生成验证报告 (t={t_fixed})...")

    # 涡量图
    x_arr = np.linspace(-2, 10, 300)
    y_arr = np.linspace(-4,  4, 150)
    X, Y  = np.meshgrid(x_arr, y_arr)

    X_f = torch.tensor(X.ravel()[:, None], dtype=torch.float32, device=device).requires_grad_(True)
    Y_f = torch.tensor(Y.ravel()[:, None], dtype=torch.float32, device=device).requires_grad_(True)
    T_f = torch.full_like(X_f, t_fixed)

    u, v, _ = model(X_f, Y_f, T_f)
    u_y = torch.autograd.grad(u.sum(), Y_f, retain_graph=True)[0]
    v_x = torch.autograd.grad(v.sum(), X_f)[0]
    omega = (v_x - u_y).detach().cpu().numpy().reshape(150, 300)

    fig, ax = plt.subplots(figsize=(13, 5))
    cf = ax.contourf(X, Y, omega, levels=100, cmap='RdBu_r', vmin=-2, vmax=2)
    plt.colorbar(cf, ax=ax, label='Vorticity ω')
    ax.add_patch(plt.Circle((0, 0), R, color='k'))
    ax.set_title(f'Vorticity at t={t_fixed} — V6')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, 'vorticity_v6.png'), dpi=300)
    plt.close(fig)
    print("  涡量图已保存")

    # 探针时间序列
    t_series = np.linspace(5, 18, 600)
    v_pts = []
    with torch.no_grad():
        for ti in t_series:
            _, v_ti, _ = model(
                torch.tensor([[2.0]], device=device),
                torch.tensor([[0.5]], device=device),
                torch.tensor([[ti]],  device=device),
            )
            v_pts.append(v_ti.item())

    v_pts = np.array(v_pts)
    fig2, ax2 = plt.subplots(figsize=(10, 3))
    ax2.plot(t_series, v_pts, lw=0.8)
    ax2.axhline(0, color='k', lw=0.5, ls='--')
    ax2.set_xlabel('t'); ax2.set_ylabel('v  at  (2, 0.5)')
    ax2.set_title('探针信号 — 有周期振荡说明涡街已形成')
    fig2.tight_layout()
    fig2.savefig(os.path.join(SAVE_DIR, 'probe_v6.png'), dpi=200)
    plt.close(fig2)
    print("  探针信号图已保存")

    # Cd
    theta = np.linspace(0, 2 * np.pi, 500)
    xs_t = torch.tensor(R * np.cos(theta)[:, None], dtype=torch.float32, device=device).requires_grad_(True)
    ys_t = torch.tensor(R * np.sin(theta)[:, None], dtype=torch.float32, device=device).requires_grad_(True)
    u_s, v_s, p_s = model(xs_t, ys_t, torch.full_like(xs_t, t_fixed))

    u_y_s = torch.autograd.grad(u_s.sum(), ys_t, retain_graph=True)[0]
    v_x_s = torch.autograd.grad(v_s.sum(), xs_t)[0]
    tau_w = (NU * (u_y_s + v_x_s)).detach().cpu().numpy().ravel()
    p_np  = p_s.detach().cpu().numpy().ravel()

    cd_p = np.trapezoid(p_np  * np.cos(theta), theta) * R
    cd_v = np.trapezoid(tau_w * np.sin(theta), theta) * R
    Cd   = abs((cd_p + cd_v) * 2.0)

    # St
    yf  = fft(v_pts - np.mean(v_pts))
    xf  = fftfreq(len(t_series), t_series[1] - t_series[0])
    pos = xf > 0
    St  = xf[pos][np.argmax(np.abs(yf[:len(t_series)//2]))] * D / U_INF

    print(f"\n{'─'*42}")
    print(f"  Drag Coefficient  Cd = {Cd:.4f}   (期望: 1.0~1.2)")
    print(f"  Strouhal Number   St = {St:.4f}   (期望: 0.16~0.18)")
    print(f"  Probe v_max          = {np.max(np.abs(v_pts)):.4f}   (>0.1 = 涡街已形成)")
    print(f"{'─'*42}")

    with open(os.path.join(SAVE_DIR, 'report_v6.txt'), 'w') as f:
        f.write("V6 Report\n")
        f.write(f"Cd = {Cd:.4f}\n")
        f.write(f"St = {St:.4f}\n")
        f.write(f"probe v_max = {np.max(np.abs(v_pts)):.4f}\n")


# ==========================================
# 7. 入口
# ==========================================
if __name__ == "__main__":
    net = train()
    run_analysis(net)
    print("\n>>> 全部完成，正在关闭实例...")
    os.system("/usr/bin/shutdown")
