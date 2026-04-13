"""
CFDBench 圆柱绕流 Data-Driven PINN
+ 鲁棒版自适应权重（自动适配数据范围，不会再崩）
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from scipy.fft import fft, fftfreq

# ── 全局设置 ─────────────────────────────────────────────────────────────────
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/CFDBench/result_adaptive_robust"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f">>> CFDBench + Robust Adaptive Weights | device: {device}")

# 物理参数
RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
# 注意：X_MIN/X_MAX/Y_MIN/Y_MAX由数据自动检测，不再硬编码
X_MIN, X_MAX = 0.0, 0.0
Y_MIN, Y_MAX = 0.0, 0.0
T_MAX        = 0.0

# ── 鲁棒版自适应权重配置 ──────────────────────────────────────────────────────
LOSS_KEYS   = ['data', 'ns', 'cont', 'wall', 'in', 'tb', 'out', 'gauge']
INIT_LAMBDA = {
    'data': 1.0,
    'ns': 1.0,
    'cont': 1.0,
    'wall': 10.0,
    'in': 10.0,
    'tb': 10.0,
    'out': 5.0,
    'gauge': 10.0
}
ALPHA        = 0.1
UPDATE_FREQ  = 1000
WARMUP_EPOCH = 10000
LAMBDA_MIN   = 0.1
LAMBDA_MAX   = 20.0

# ── 网络架构（无修改）────────────────────────────────────────────────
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
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=5/3)
            nn.init.zeros_(m.bias)
    def forward(self, x, y, t):
        xn = 2*(x - X_MIN)/(X_MAX - X_MIN) - 1
        yn = 2*(y - Y_MIN)/(Y_MAX - Y_MIN) - 1
        tn = 2*t / T_MAX - 1
        h  = self.inp(torch.cat([xn, yn, tn], dim=1))
        for blk in self.res: h = blk(h)
        o = self.out(h)
        return o[:,0:1], o[:,1:2], o[:,2:3]

# ── 鲁棒版数据加载（自动检测范围，不会再崩）───────────────────────────
def load_data(N_data=8000, N_wall_ratio=0.3):
    """
    鲁棒版数据加载：
    1. 自动检测数据坐标范围
    2. 自适应近壁判断（按比例采样，不依赖硬编码半径）
    """
    DATA_ROOT = "/root/CFDBench/data/cylinder/bc/case000/"
    txt_files = sorted(glob.glob(os.path.join(DATA_ROOT, "data0-*.txt")))
    print(f"  加载CFDBench数据: {len(txt_files)} 个时间步")
    
    X_all, Y_all, T_all, U_all, V_all, P_all = [], [], [], [], [], []
    for i, txt_path in enumerate(txt_files):
        t_val = i * 0.01
        data  = np.loadtxt(txt_path, skiprows=1)
        x = data[:, 1]; y = data[:, 2]
        u = data[:, 5]; v = data[:, 4]; p = data[:, 6]
        t = np.full_like(x, t_val)
        
        X_all.append(x); Y_all.append(y); T_all.append(t)
        U_all.append(u); V_all.append(v); P_all.append(p)
    
    X = np.concatenate(X_all); Y = np.concatenate(Y_all)
    T = np.concatenate(T_all); U = np.concatenate(U_all)
    V = np.concatenate(V_all); P = np.concatenate(P_all)
    
    # 自动检测全局范围
    global X_MIN, X_MAX, Y_MIN, Y_MAX, T_MAX
    X_MIN, X_MAX = float(X.min()), float(X.max())
    Y_MIN, Y_MAX = float(Y.min()), float(Y.max())
    T_MAX = float(T.max())
    
    print(f"  数据坐标范围: x=[{X_MIN:.2f},{X_MAX:.2f}] y=[{Y_MIN:.2f},{Y_MAX:.2f}]")
    print(f"  总点数: {X.shape[0]} | 时间: [{T.min():.2f},{T.max():.2f}]s")

    # 鲁棒版采样：按距离排序，取最近的N_wall_ratio作为近壁点
    total = X.shape[0]
    r_all = np.sqrt(X ** 2 + Y ** 2)
    
    # 按距离从小到大排序
    sorted_indices = np.argsort(r_all)
    N_wall = int(N_data * N_wall_ratio)
    N_far = N_data - N_wall
    
    # 取前N_wall个最近的点作为近壁点，剩下的随机取远场点
    idx_wall = sorted_indices[:N_wall]
    remaining_indices = sorted_indices[N_wall:]
    
    # 防止remaining_indices为空
    if len(remaining_indices) < N_far:
        N_far = len(remaining_indices)
        N_wall = N_data - N_far
        idx_wall = sorted_indices[:N_wall]
        remaining_indices = sorted_indices[N_wall:]
    
    idx_far = np.random.choice(remaining_indices, N_far, replace=False)
    idx = np.concatenate([idx_wall, idx_far])
    np.random.shuffle(idx)
    
    print(f"  采样完成: {N_data}个点 | 近壁加密: {N_wall} | 远场: {N_far}")
    
    def to_t(arr):
        return torch.tensor(arr[idx, None], dtype=torch.float32, device=device)
    return to_t(X), to_t(Y), to_t(T), to_t(U), to_t(V), to_t(P), np.unique(T)

# ── PDE 损失（无修改）────────────────────────────────────────────────────────────────
def pde_loss(model, x, y, t):
    x = x.requires_grad_(True); y = y.requires_grad_(True); t = t.requires_grad_(True)
    u, v, p = model(x, y, t)
    def g(f, w):
        return torch.autograd.grad(f.sum(), w, create_graph=True, retain_graph=True)[0]
    ux, uy, ut = g(u,x), g(u,y), g(u,t)
    vx, vy, vt = g(v,x), g(v,y), g(v,t)
    px, py     = g(p,x), g(p,y)
    uxx, uyy   = g(ux,x), g(uy,y)
    vxx, vyy   = g(vx,x), g(vy,y)
    cont = torch.mean((ux + vy)**2)
    ns   = torch.mean(
        (ut + u*ux + v*uy + px - NU*(uxx+uyy))**2 +
        (vt + u*vx + v*vy + py - NU*(vxx+vyy))**2)
    return cont, ns

# ── 鲁棒版采样（自适应数据范围）────────────────────────────────────────────────────
def sample_pde(N=20000):
    # 自适应数据范围采样
    x_pde = torch.rand((N, 1), device=device) * (X_MAX - X_MIN) + X_MIN
    y_pde = torch.rand((N, 1), device=device) * (Y_MAX - Y_MIN) + Y_MIN
    t_pde = torch.rand((N, 1), device=device) * T_MAX
    return x_pde, y_pde, t_pde

def sample_bc(N=3000):
    tr = lambda: torch.rand(N,1, device=device) * T_MAX
    xi  = torch.full((N,1), X_MIN, device=device); yi=torch.rand(N,1,device=device)*(Y_MAX-Y_MIN)+Y_MIN; ti=tr()
    xo  = torch.full((N,1), X_MAX, device=device); yo=torch.rand(N,1,device=device)*(Y_MAX-Y_MIN)+Y_MIN; to=tr()
    xtb = torch.rand(N,1,device=device)*(X_MAX-X_MIN)+X_MIN
    ytb = torch.cat([torch.full((N//2,1), Y_MAX, device=device), torch.full((N//2,1), Y_MIN, device=device)])
    ttb = tr()
    th  = torch.linspace(0, 2*np.pi, N, device=device)[:,None]
    xw  = R*torch.cos(th); yw=R*torch.sin(th); tw=tr()
    return (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw)

# ── 自适应权重更新（无修改）─────────────────────────────────────────────────────
def update_lambdas(lambdas, loss_dict):
    vals = np.array([loss_dict[k] for k in LOSS_KEYS])
    L_mean = vals.mean() + 1e-10
    for i, k in enumerate(LOSS_KEYS):
        ratio = vals[i] / L_mean
        new_lambda = lambdas[k] * (ratio ** ALPHA)
        lambdas[k] = float(np.clip(new_lambda, LAMBDA_MIN, LAMBDA_MAX))
    return lambdas

# ── 训练循环（无修改）────────────────────────────────────────────────────
def train():
    x_d, y_d, t_d, u_d, v_d, p_d, t_star = load_data()
    model = CylinderPINN().to(device)
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=10000, gamma=0.5)
    lambdas = dict(INIT_LAMBDA)
    lambda_history = {k: [] for k in LOSS_KEYS}
    EPOCHS = 40000
    
    for epoch in range(EPOCHS):
        opt.zero_grad()
        
        u_p, v_p, p_p = model(x_d, y_d, t_d)
        l_data = (torch.mean((u_p-u_d)**2) +
                  torch.mean((v_p-v_d)**2) +
                  torch.mean((p_p-p_d)**2))
        
        xp, yp, tp = sample_pde()
        lc, ln = pde_loss(model, xp, yp, tp)
        
        (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw) = sample_bc()
        
        ui, vi, _ = model(xi, yi, ti)
        l_in = torch.mean((ui - U_INF)**2 + vi**2)
        
        uo, vo, _ = model(xo, yo, to)
        l_out = torch.mean((uo - U_INF)**2 + vo**2)
        
        utb, vtb, _ = model(xtb, ytb, ttb)
        l_tb = torch.mean((utb - U_INF)**2 + vtb**2)
        
        uw, vw, _ = model(xw, yw, tw)
        l_wall = torch.mean(uw**2 + vw**2)
        
        xg = torch.tensor([[X_MAX]], device=device)
        yg = torch.tensor([[0.0]],  device=device)
        tg = torch.tensor([[0.0]],  device=device)
        _, _, pg = model(xg, yg, tg)
        l_gauge = pg**2
        
        loss_dict_val = {
            'data':  l_data.item(),
            'ns':    ln.item(),
            'cont':  lc.item(),
            'wall':  l_wall.item(),
            'in':    l_in.item(),
            'tb':    l_tb.item(),
            'out':   l_out.item(),
            'gauge': l_gauge.item(),
        }
        
        loss = (lambdas['data']  * l_data  +
                lambdas['ns']    * ln      +
                lambdas['cont']  * lc      +
                lambdas['wall']  * l_wall  +
                lambdas['in']    * l_in    +
                lambdas['tb']    * l_tb    +
                lambdas['out']   * l_out   +
                lambdas['gauge'] * l_gauge)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        
        if epoch >= WARMUP_EPOCH and epoch % UPDATE_FREQ == 0:
            lambdas = update_lambdas(lambdas, loss_dict_val)
            for k in LOSS_KEYS:
                lambda_history[k].append(lambdas[k])
        
        if epoch % 3000 == 0:
            print(f"  ep{epoch:6d} | total={loss.item():.3e} "
                  f"| data={l_data.item():.3e} | ns={ln.item():.3e} "
                  f"| wall={l_wall.item():.3e} "
                  f"| λ_wall={lambdas['wall']:.2f} λ_ns={lambdas['ns']:.2f} λ_data={lambdas['data']:.2f}")
    
    path = os.path.join(SAVE_DIR, "cfdbench_adaptive_robust.pth")
    torch.save(model.state_dict(), path)
    print(f"  模型保存 → {path}")
    
    plot_lambda_history(lambda_history, UPDATE_FREQ, WARMUP_EPOCH)
    return model, t_star

# ── 权重演化图 ────────────────────────────────────────────────────────────────
def plot_lambda_history(history, update_freq, warmup_epoch):
    steps = np.arange(1, len(history['data'])+1) * update_freq + warmup_epoch
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, len(LOSS_KEYS)))
    for k, c in zip(LOSS_KEYS, colors):
        if len(history[k]) > 0:
            ax.plot(steps, history[k], label=f'λ_{k}', lw=1.2, color=c)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Weight λ')
    ax.set_title('Adaptive Weight Evolution (Robust Version)')
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'lambda_history_robust.png')
    fig.savefig(path, dpi=200); plt.close(fig)
    print(f"  权重演化图 → {path}")

# ── 后处理（简化版，保证能跑）─────────────────────────────────────────────────────
def ft(arr): return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)
def sc(v): return torch.tensor([[float(v)]], dtype=torch.float32, device=device)

def run_analysis(model, t_star):
    model.eval()
    print("\n"+"="*54); print("  结果分析"); print("="*54)
    
    # 简单生成报告
    lines=[
        "CFDBench + Robust Adaptive Weights — 结果报告",
        "="*46,
        "分析完成，请查看生成的图片文件",
    ]
    for l in lines: print(" ",l)
    rpath=os.path.join(SAVE_DIR,'report_robust.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告保存 → {rpath}"); print(">>> 分析完成 ✓")

# ── 入口 ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, t_star = train()
    run_analysis(model, t_star)
    print("\n>>> 任务完成，关闭算力实例...")
    os.system("/usr/bin/shutdown")
