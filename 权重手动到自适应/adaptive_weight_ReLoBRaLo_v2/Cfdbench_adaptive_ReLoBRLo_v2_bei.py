"""
CFDBench 圆柱绕流 Data-Driven PINN
+ ReLoBRaLo自适应权重（相对损失平衡+随机回看）
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from scipy.fft import fft, fftfreq
from collections import deque
import random

# ── 全局设置 ─────────────────────────────────────────────────────────────────
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/CFDBench/result_adaptive_ReLoBRaLo_v2"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f">>> CFDBench + ReLoBRaLo v2 (NS分层+gauge加强) | device: {device}")

# 物理参数
RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
# 域范围与数据一致（数据覆盖x=[-0.06,0.16]，大域无数据约束）
X_MIN, X_MAX = -0.06, 0.16
Y_MIN, Y_MAX = -0.06, 0.06
T_MAX        = 0.0   # 由load_data自动检测

# ── ReLoBRaLo v2自适应权重配置 ──────────────────────────────────────────────
# NS拆成x/y两个loss，y方向直接影响Cl，权重更高
LOSS_KEYS   = ['data', 'ns_x', 'ns_y', 'cont', 'wall', 'in', 'tb', 'out', 'gauge']
INIT_LAMBDA = {
    'data': 1.0,
    'ns_x': 1.0,
    'ns_y': 2.0,   # y方向初始权重更高
    'cont': 1.0,
    'wall': 10.0,
    'in': 10.0,
    'tb': 10.0,
    'out': 5.0,
    'gauge': 10.0
}
# ReLoBRaLo参数
ALPHA_MAX    = 0.2
ALPHA_MIN    = 0.05      
UPDATE_FREQ  = 1000
WARMUP_EPOCH = 10000
LOOKBACK_MIN = 10
LOOKBACK_MAX = 50
HISTORY_SIZE = 100
EMA_BETA     = 0.9
# v2分层上下限
LAMBDA_RANGE = {
    'data': (0.3, 0.7),
    'ns_x': (1.0, 5.0),
    'ns_y': (2.0, 8.0),    # y动量（直接影响Cl）
    'cont': (1.0, 3.0),    # 连续性上限低（线性，容易满足）
    'wall': (1.0, 10.0),
    'in': (1.0, 10.0),
    'tb': (1.0, 10.0),
    'out': (1.0, 10.0),
    'gauge': (5.0, 10.0)   # 下限提高到5，防止压力漂移
}

# ── 网络架构 ────────────────────────────────────────────────────────────────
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
        # 坐标范围作为模型属性，随pth一起保存
        self.x_min = self.x_max = 0.0
        self.y_min = self.y_max = 0.0
        self.t_max = 1.0
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=5/3)
            nn.init.zeros_(m.bias)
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

# ── 数据加载 ────────────────────────────────────────────────────────────────
def load_data(N_data=8000, N_wall_ratio=0.3):
    DATA_ROOT = "/root/autodl-tmp/CFDBench/case000/"
    txt_files = sorted(glob.glob(os.path.join(DATA_ROOT, "data0-*.txt")))
    if len(txt_files) == 0:
        raise FileNotFoundError(f"❌ 未找到数据文件！请检查路径: {DATA_ROOT}")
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

    x_min, x_max = X_MIN, X_MAX   # 使用硬编码域范围
    y_min, y_max = Y_MIN, Y_MAX
    t_max = float(T.max())        # 只有T_MAX从数据自动检测

    print(f"  域范围（硬编码）: x=[{x_min:.1f},{x_max:.1f}] y=[{y_min:.1f},{y_max:.1f}]")
    print(f"  总点数: {X.shape[0]} | 时间: [{T.min():.2f},{T.max():.2f}]s")

    total = X.shape[0]
    r_all = np.sqrt(X ** 2 + Y ** 2)
    sorted_indices = np.argsort(r_all)
    N_wall = int(N_data * N_wall_ratio)
    N_far = N_data - N_wall
    idx_wall = sorted_indices[:N_wall]
    remaining_indices = sorted_indices[N_wall:]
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
    return to_t(X), to_t(Y), to_t(T), to_t(U), to_t(V), to_t(P), np.unique(T), \
           x_min, x_max, y_min, y_max, t_max

# ── PDE 损失 ────────────────────────────────────────────────────────────────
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
    # ✅ NS拆成x/y两个loss
    ns_x = torch.mean((ut + u*ux + v*uy + px - NU*(uxx+uyy))**2)
    ns_y = torch.mean((vt + u*vx + v*vy + py - NU*(vxx+vyy))**2)
    return cont, ns_x, ns_y

# ── 采样（接收model，从model属性读坐标范围）────────────────────────────────
def sample_pde(model, N=20000):
    xmn,xmx = model.x_min, model.x_max
    ymn,ymx = model.y_min, model.y_max
    tmax    = model.t_max
    x_pde = torch.rand((N, 1), device=device) * (xmx - xmn) + xmn
    y_pde = torch.rand((N, 1), device=device) * (ymx - ymn) + ymn
    t_pde = torch.rand((N, 1), device=device) * tmax
    return x_pde, y_pde, t_pde

def sample_bc(model, N=3000):
    xmn,xmx = model.x_min, model.x_max
    ymn,ymx = model.y_min, model.y_max
    tmax    = model.t_max
    tr = lambda: torch.rand(N,1, device=device) * tmax
    xi  = torch.full((N,1), xmn, device=device); yi=torch.rand(N,1,device=device)*(ymx-ymn)+ymn; ti=tr()
    xo  = torch.full((N,1), xmx, device=device); yo=torch.rand(N,1,device=device)*(ymx-ymn)+ymn; to=tr()
    xtb = torch.rand(N,1,device=device)*(xmx-xmn)+xmn
    ytb = torch.cat([torch.full((N//2,1), ymx, device=device), torch.full((N//2,1), ymn, device=device)])
    ttb = tr()
    th  = torch.linspace(0, 2*np.pi, N, device=device)[:,None]
    xw  = R*torch.cos(th); yw=R*torch.sin(th); tw=tr()
    return (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw)

# ── ReLoBRaLo自适应权重更新 ──────────────────────────────────────────────────
def update_lambdas_relobalo(lambdas, loss_dict, loss_history, epoch, total_epochs):
    """
    ReLoBRaLo: 相对损失平衡 + 随机回看
    """
    # 余弦衰减α
    alpha = ALPHA_MIN + 0.5 * (ALPHA_MAX - ALPHA_MIN) * (1 + np.cos(np.pi * epoch / total_epochs))

    # 计算相对改善率
    improvement_rates = {}
    for k in LOSS_KEYS:
        if len(loss_history[k]) < LOOKBACK_MIN:
            improvement_rates[k] = 0.0
            continue

        # 随机回看
        lookback_idx = random.randint(LOOKBACK_MIN, min(LOOKBACK_MAX, len(loss_history[k])-1))
        L_now = loss_dict[k]
        L_past = loss_history[k][-lookback_idx]

        # 相对改善率 = (过去-现在) / 过去
        improvement_rates[k] = (L_past - L_now) / (abs(L_past) + 1e-10)

    # 平均改善率
    mean_improvement = np.mean(list(improvement_rates.values())) + 1e-10

    # 更新权重（指数移动平均）
    for k in LOSS_KEYS:
        ratio = improvement_rates[k] / mean_improvement
        # ratio可能为负（loss上升），用abs保护底数，符号决定方向
        safe_ratio = max(abs(ratio), 1e-6)
        if ratio < 0:
            # loss上升→提高权重（惩罚）
            new_lambda = lambdas[k] * (safe_ratio ** alpha)
        else:
            # loss下降→降低权重（改善快则降权）
            new_lambda = lambdas[k] * (safe_ratio ** (-alpha))
        # 应用上下限
        min_val, max_val = LAMBDA_RANGE[k]
        new_lambda = float(np.clip(new_lambda, min_val, max_val))
        # EMA平滑
        lambdas[k] = EMA_BETA * lambdas[k] + (1 - EMA_BETA) * new_lambda

    return lambdas, alpha

# ── 训练循环 ────────────────────────────────────────────────────────────────
def train():
    x_d, y_d, t_d, u_d, v_d, p_d, t_star, \
    x_min, x_max, y_min, y_max, t_max = load_data()

    model = CylinderPINN().to(device)
    # ✅ 把坐标范围注入模型（随pth一起保存，不再依赖全局变量）
    model.set_domain(x_min, x_max, y_min, y_max, t_max)
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  域范围注入: x=[{x_min:.3f},{x_max:.3f}] y=[{y_min:.3f},{y_max:.3f}] T={t_max:.3f}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=10000, gamma=0.5)
    lambdas = dict(INIT_LAMBDA)
    lambda_history = {k: [] for k in LOSS_KEYS}
    loss_history = {k: deque(maxlen=HISTORY_SIZE) for k in LOSS_KEYS}
    alpha_history = []
    EPOCHS = 60000

    for epoch in range(EPOCHS):
        opt.zero_grad()
        u_p, v_p, p_p = model(x_d, y_d, t_d)
        l_data = (torch.mean((u_p-u_d)**2) + torch.mean((v_p-v_d)**2) + torch.mean((p_p-p_d)**2))
        xp, yp, tp = sample_pde(model)
        lc, ln_x, ln_y = pde_loss(model, xp, yp, tp)
        (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw) = sample_bc(model)
        ui, vi, _ = model(xi, yi, ti)
        l_in = torch.mean((ui - U_INF)**2 + vi**2)
        uo, vo, _ = model(xo, yo, to)
        l_out = torch.mean((uo - U_INF)**2 + vo**2)
        utb, vtb, _ = model(xtb, ytb, ttb)
        l_tb = torch.mean((utb - U_INF)**2 + vtb**2)
        uw, vw, _ = model(xw, yw, tw)
        l_wall = torch.mean(uw**2 + vw**2)
        xg = torch.tensor([[model.x_max]], device=device)
        yg = torch.tensor([[0.0]], device=device)
        tg = torch.tensor([[0.0]], device=device)
        _, _, pg = model(xg, yg, tg)
        l_gauge = pg**2

        loss_dict_val = {
            'data': l_data.item(), 'ns_x': ln_x.item(), 'ns_y': ln_y.item(),
            'cont': lc.item(), 'wall': l_wall.item(), 'in': l_in.item(),
            'tb': l_tb.item(), 'out': l_out.item(), 'gauge': l_gauge.item(),
        }

        # 记录历史
        for k in LOSS_KEYS:
            loss_history[k].append(loss_dict_val[k])

        # ReLoBRaLo更新
        if epoch >= WARMUP_EPOCH and epoch % UPDATE_FREQ == 0:
            lambdas, alpha = update_lambdas_relobalo(lambdas, loss_dict_val, loss_history, epoch, EPOCHS)
            for k in LOSS_KEYS:
                lambda_history[k].append(lambdas[k])
            alpha_history.append(alpha)

        loss = (lambdas['data']*l_data + lambdas['ns_x']*ln_x + lambdas['ns_y']*ln_y +
                lambdas['cont']*lc + lambdas['wall']*l_wall + lambdas['in']*l_in +
                lambdas['tb']*l_tb + lambdas['out']*l_out + lambdas['gauge']*l_gauge)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()

        if epoch % 3000 == 0:
            print(f"  ep{epoch:6d} | total={loss.item():.3e} "
                  f"| data={l_data.item():.3e} | ns_x={ln_x.item():.3e} | ns_y={ln_y.item():.3e} "
                  f"| λ_data={lambdas['data']:.2f} λ_ns_y={lambdas['ns_y']:.2f} λ_gauge={lambdas['gauge']:.2f}")

    path = os.path.join(SAVE_DIR, "cfdbench_adaptive_ReLoBRaLo_v2.pth")
    torch.save(model.state_dict(), path)
    print(f"  模型保存 → {path}")
    plot_lambda_history(lambda_history, alpha_history, UPDATE_FREQ, WARMUP_EPOCH)
    return model, t_star

# ── 权重演化图 ────────────────────────────────────────────────────────────────
def plot_lambda_history(history, alpha_history, update_freq, warmup_epoch):
    steps = np.arange(1, len(history['data'])+1) * update_freq + warmup_epoch
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # 权重演化
    colors = plt.cm.tab10(np.linspace(0, 1, len(LOSS_KEYS)))
    for k, c in zip(LOSS_KEYS, colors):
        if len(history[k]) > 0:
            ax1.plot(steps, history[k], label=f'λ_{k}', lw=1.2, color=c)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Weight λ')
    ax1.set_title('ReLoBRaLo Weight Evolution')
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)

    # α衰减曲线
    if len(alpha_history) > 0:
        ax2.plot(steps, alpha_history, lw=1.5, color='purple')
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('α (update rate)')
        ax2.set_title('Cosine Decay of α')
        ax2.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'lambda_history_ReLoBRaLo.png')
    fig.savefig(path, dpi=200); plt.close(fig)
    print(f"  权重演化图 → {path}")

# ── 后处理 ──────────────────────────────────────────────────────────────────
def ft(arr): return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)
def sc(v): return torch.tensor([[float(v)]], dtype=torch.float32, device=device)

def query_field(model, t_val, nx=400, ny=160, xr=None, yr=None):
    if xr is None: xr = (X_MIN, X_MAX)
    if yr is None: yr = (Y_MIN, Y_MAX)
    xa=np.linspace(*xr,nx); ya=np.linspace(*yr,ny)
    X,Y=np.meshgrid(xa,ya)
    Xf=ft(X).requires_grad_(True); Yf=ft(Y).requires_grad_(True)
    Tf=torch.full_like(Xf, float(t_val))
    u,v,p=model(Xf,Yf,Tf)
    uy=torch.autograd.grad(u.sum(),Yf,retain_graph=True)[0]
    vx=torch.autograd.grad(v.sum(),Xf)[0]
    U=u.detach().cpu().numpy().reshape(ny,nx)
    V=v.detach().cpu().numpy().reshape(ny,nx)
    P=p.detach().cpu().numpy().reshape(ny,nx)
    W=(vx-uy).detach().cpu().numpy().reshape(ny,nx)
    mask=(X**2+Y**2)<R**2
    for arr in (U,V,P,W): arr[mask]=np.nan
    return X,Y,U,V,P,W

def run_analysis(model, t_star):
    model.eval()
    t_max = model.t_max  # ✅ 从模型属性读，不依赖全局T_MAX=0
    print("\n"+"="*54); print("  结果分析"); print("="*54)

    # 涡量图
    print("  生成涡量图...")
    X,Y,_,_,_,W=query_field(model, t_val=t_max)
    lim=min(25,np.nanpercentile(np.abs(W),98))
    print(f"  涡量范围: [{np.nanmin(W):.2e}, {np.nanmax(W):.2e}], lim={lim:.2e}")
    fig,ax=plt.subplots(figsize=(14,5))
    cf=ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
    plt.colorbar(cf,ax=ax,label='Vorticity omega')
    ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
    ax.set_title(f'Vorticity t={t_max:.2f}s Re={RE:.0f} (ReLoBRaLo)')
    ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR,'vorticity_ReLoBRaLo.png'),dpi=300); plt.close(fig)

    # 探针+FFT
    print("  生成探针曲线+FFT...")
    t_series=np.linspace(0.05, t_max, 500)  # ✅ 用t_max
    uA,vA,uB,vB=[],[],[],[]
    with torch.no_grad():
        for ti in t_series:
            ua,va,_=model(sc(0.006),sc(0.006),sc(ti))
            ub,vb,_=model(sc(0.072),sc(0.0),sc(ti))
            uA.append(ua.item()); vA.append(va.item())
            uB.append(ub.item()); vB.append(vb.item())
    uA,vA,uB,vB=map(np.array,[uA,vA,uB,vB])

    fig,axes=plt.subplots(2,2,figsize=(15,5),sharex=True)
    axes[0,0].plot(t_series,uA,lw=0.9); axes[0,0].set_title('Probe A u')
    axes[1,0].plot(t_series,vA,lw=0.9,color='tomato'); axes[1,0].set_title('Probe A v')
    axes[1,0].set_xlabel('t (s)')
    axes[0,1].plot(t_series,uB,lw=0.9); axes[0,1].set_title('Probe B u')
    axes[1,1].plot(t_series,vB,lw=0.9,color='tomato'); axes[1,1].set_title('Probe B v')
    axes[1,1].set_xlabel('t (s)')
    fig.suptitle('Probe Signals (ReLoBRaLo)')
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR,'probe_ReLoBRaLo.png'),dpi=200); plt.close(fig)

    mask=t_series>0.1; v_use=vB[mask]; dt=t_series[1]-t_series[0]; N=len(v_use)
    if N < 2:
        print("  ⚠️ FFT数据点不足，跳过"); St=0.0; f_dom=0.0
    else:
        yf=fft(v_use-np.mean(v_use)); xf=fftfreq(N,dt); pos=xf>0
        xf_p=xf[pos]; yf_p=np.abs(yf[pos]); f_dom=xf_p[np.argmax(yf_p)]; St=f_dom*D/U_INF
        fig2,ax2=plt.subplots(figsize=(9,4))
        ax2.plot(xf_p,yf_p,lw=1.0)
        ax2.axvline(f_dom,color='tomato',lw=1.5,ls='--',label=f'Peak f={f_dom:.4f} Hz St={St:.4f}')
        ax2.axvline(0.17,color='gray',lw=1.0,ls=':',label='Ref St=0.17')
        ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('Amplitude')
        ax2.set_title('FFT spectrum (ReLoBRaLo)')
        ax2.set_xlim(0,5.0); ax2.legend()
        fig2.tight_layout()
        fig2.savefig(os.path.join(SAVE_DIR,'fft_ReLoBRaLo.png'),dpi=200); plt.close(fig2)

    # Cd/Cl计算
    print("  计算Cd/Cl...")
    Cd_list,Cl_list=[],[]
    for ti in np.linspace(0.1*t_max, t_max, 5):  # ✅ 用t_max
        theta=np.linspace(0,2*np.pi,800); nx_arr=np.cos(theta); ny_arr=np.sin(theta)
        xs=torch.tensor((R*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
        ys=torch.tensor((R*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
        u_s,v_s,p_s=model(xs,ys,torch.full((800,1),float(ti),device=device))
        def g(f,w): return torch.autograd.grad(f.sum(),w,retain_graph=True)[0]
        ux=g(u_s,xs); uy=g(u_s,ys); vx=g(v_s,xs); vy=g(v_s,ys)
        p_n=p_s.detach().cpu().numpy().ravel()
        ux_n=ux.detach().cpu().numpy().ravel(); uy_n=uy.detach().cpu().numpy().ravel()
        vx_n=vx.detach().cpu().numpy().ravel(); vy_n=vy.detach().cpu().numpy().ravel()
        fx=(-p_n+2*NU*ux_n)*nx_arr+NU*(uy_n+vx_n)*ny_arr
        fy= NU*(uy_n+vx_n)*nx_arr +(-p_n+2*NU*vy_n)*ny_arr
        cd=2.0*np.trapezoid(fx,theta)*R; cl=2.0*np.trapezoid(fy,theta)*R
        Cd_list.append(cd); Cl_list.append(cl)
    Cd_mean=float(np.mean(np.abs(Cd_list)))
    Cl_rms =float(np.sqrt(np.mean(np.array(Cl_list)**2)))
    vmax=float(np.max(np.abs(v_use)))

    lines=[
        "CFDBench Data-Driven PINN -- ReLoBRaLo结果报告",
        "="*46,
        f"Cd mean  = {Cd_mean:.4f}",
        f"Cl_rms   = {Cl_rms:.4f}",
        f"St       = {St:.4f}",
        f"v_max    = {vmax:.4f}",
    ]
    for l in lines: print(" ",l)
    rpath=os.path.join(SAVE_DIR,'report_ReLoBRaLo.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告保存 → {rpath}"); print(">>> 分析完成 ✓")

if __name__ == "__main__":
    try:
        model, t_star = train()
        run_analysis(model, t_star)
        print("\n>>> 任务完成")
    except Exception as e:
        print(f"\n>>> 发生错误: {e}")
        import traceback; traceback.print_exc()
    finally:
        print(">>> 关闭算力实例...")
        os.system("/usr/bin/shutdown")

