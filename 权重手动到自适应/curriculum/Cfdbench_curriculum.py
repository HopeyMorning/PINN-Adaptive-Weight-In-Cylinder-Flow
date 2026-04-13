"""
CFDBench 圆柱绕流 Data-Driven PINN — 课程学习版
阶段0 (0-6000):    data=1.0, 其余=0.3
阶段1 (6000-24000): GradNorm, data[0.3,0.5] cont[1,3] ns_x[1,5] ns_y[2,8]
阶段2 (24000-60000): ReLoBRaLo, α∈[0.2,0.9]余弦, ns_y额外×1.5
目的：验证课程学习能否在St稳定的基础上改善Cl
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os, glob, random
from scipy.fft import fft, fftfreq
from collections import deque

device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/CFDBench/result_curriculum"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f">>> CFDBench Curriculum Learning | device: {device}")

RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
X_MIN, X_MAX = 0.0, 0.0
Y_MIN, Y_MAX = 0.0, 0.0
T_MAX        = 0.0

# ── 课程阶段 ──────────────────────────────────────────────────────────────────
PHASE0_END   = 6000
PHASE1_END   = 24000
TOTAL_EPOCHS = 60000

LOSS_KEYS = ['data', 'cont', 'ns_x', 'ns_y', 'wall', 'in', 'tb', 'out', 'gauge']

LAMBDA_P0 = {k: (1.0 if k == 'data' else 0.3) for k in LOSS_KEYS}

LAMBDA_RANGE = {
    'data':  (0.3, 0.5),
    'cont':  (1.0, 3.0),
    'ns_x':  (1.0, 5.0),
    'ns_y':  (2.0, 8.0),
    'wall':  (1.0, 10.0),
    'in':    (1.0, 10.0),
    'tb':    (1.0, 10.0),
    'out':   (1.0, 5.0),
    'gauge': (5.0, 10.0),
}
LAMBDA_P1_INIT = {k: (v[0]+v[1])/2.0 for k, v in LAMBDA_RANGE.items()}

# GradNorm
GRADNORM_ALPHA = 0.1
GRADNORM_LR    = 0.02
GRADNORM_FREQ  = 1000

# ReLoBRaLo (阶段2)
ALPHA_MAX_P2  = 0.9
ALPHA_MIN_P2  = 0.2
NS_Y_EXTRA    = 1.5
UPDATE_FREQ   = 500
LOOKBACK_MIN  = 10
LOOKBACK_MAX  = 50
HISTORY_SIZE  = 100
EMA_BETA      = 0.9

# ── 网络 ──────────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.l1 = nn.Linear(h, h); self.l2 = nn.Linear(h, h); self.act = nn.Tanh()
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
            nn.init.xavier_normal_(m.weight, gain=5/3); nn.init.zeros_(m.bias)
    def forward(self, x, y, t):
        xn = 2*(x-X_MIN)/(X_MAX-X_MIN+1e-8)-1
        yn = 2*(y-Y_MIN)/(Y_MAX-Y_MIN+1e-8)-1
        tn = 2*t/(T_MAX+1e-8)-1
        h  = self.inp(torch.cat([xn,yn,tn],dim=1))
        for blk in self.res: h = blk(h)
        o = self.out(h); return o[:,0:1], o[:,1:2], o[:,2:3]

# ── 数据加载 ──────────────────────────────────────────────────────────────────
def load_data(N_data=8000, N_wall_ratio=0.3):
    DATA_ROOT = "/root/autodl-tmp/CFDBench/case000/"
    txt_files = sorted(glob.glob(os.path.join(DATA_ROOT, "data0-*.txt")))
    if not txt_files:
        raise FileNotFoundError(f"未找到数据文件: {DATA_ROOT}")
    print(f"  加载CFDBench数据: {len(txt_files)} 个时间步")
    X_all,Y_all,T_all,U_all,V_all,P_all=[],[],[],[],[],[]
    for i, fp in enumerate(txt_files):
        d = np.loadtxt(fp, skiprows=1); t_val = i*0.01
        X_all.append(d[:,1]); Y_all.append(d[:,2]); T_all.append(np.full(len(d[:,1]),t_val))
        U_all.append(d[:,5]); V_all.append(d[:,4]); P_all.append(d[:,6])
    X=np.concatenate(X_all); Y=np.concatenate(Y_all); T=np.concatenate(T_all)
    U=np.concatenate(U_all); V=np.concatenate(V_all); P=np.concatenate(P_all)
    global X_MIN, X_MAX, Y_MIN, Y_MAX, T_MAX
    X_MIN, X_MAX = float(X.min()), float(X.max())
    Y_MIN, Y_MAX = float(Y.min()), float(Y.max())
    T_MAX = float(T.max())
    print(f"  数据坐标范围: x=[{X_MIN:.2f},{X_MAX:.2f}] y=[{Y_MIN:.2f},{Y_MAX:.2f}]")
    print(f"  总点数: {X.shape[0]} | 时间: [{T.min():.2f},{T.max():.2f}]s")
    r_all = np.sqrt(X**2+Y**2); si = np.argsort(r_all)
    N_wall = int(N_data*N_wall_ratio); N_far = N_data-N_wall
    idx_wall = si[:N_wall]; rem = si[N_wall:]
    if len(rem) < N_far: N_far=len(rem); N_wall=N_data-N_far; idx_wall=si[:N_wall]; rem=si[N_wall:]
    idx = np.concatenate([idx_wall, np.random.choice(rem,N_far,replace=False)])
    np.random.shuffle(idx)
    print(f"  采样: {N_data}点 | 近壁: {N_wall} | 远场: {N_far}")
    def tt(a): return torch.tensor(a[idx,None],dtype=torch.float32,device=device)
    return tt(X),tt(Y),tt(T),tt(U),tt(V),tt(P),np.unique(T)

# ── PDE损失（分离ns_x/ns_y）──────────────────────────────────────────────────
def pde_loss(model, x, y, t):
    x=x.requires_grad_(True); y=y.requires_grad_(True); t=t.requires_grad_(True)
    u,v,p = model(x,y,t)
    def g(f,w): return torch.autograd.grad(f.sum(),w,create_graph=True,retain_graph=True)[0]
    ux,uy,ut = g(u,x),g(u,y),g(u,t)
    vx,vy,vt = g(v,x),g(v,y),g(v,t)
    px,py    = g(p,x),g(p,y)
    uxx,uyy  = g(ux,x),g(uy,y)
    vxx,vyy  = g(vx,x),g(vy,y)
    cont = torch.mean((ux+vy)**2)
    ns_x = torch.mean((ut+u*ux+v*uy+px-NU*(uxx+uyy))**2)
    ns_y = torch.mean((vt+u*vx+v*vy+py-NU*(vxx+vyy))**2)
    return cont, ns_x, ns_y

# ── 采样 ──────────────────────────────────────────────────────────────────────
def sample_pde(N=20000):
    return (torch.rand(N,1,device=device)*(X_MAX-X_MIN)+X_MIN,
            torch.rand(N,1,device=device)*(Y_MAX-Y_MIN)+Y_MIN,
            torch.rand(N,1,device=device)*T_MAX)

def sample_bc(N=3000):
    tr = lambda: torch.rand(N,1,device=device)*T_MAX
    xi=torch.full((N,1),X_MIN,device=device); yi=torch.rand(N,1,device=device)*(Y_MAX-Y_MIN)+Y_MIN
    xo=torch.full((N,1),X_MAX,device=device); yo=torch.rand(N,1,device=device)*(Y_MAX-Y_MIN)+Y_MIN
    xtb=torch.rand(N,1,device=device)*(X_MAX-X_MIN)+X_MIN
    ytb=torch.cat([torch.full((N//2,1),Y_MAX,device=device),torch.full((N//2,1),Y_MIN,device=device)])
    th=torch.linspace(0,2*np.pi,N,device=device)[:,None]
    xw=R*torch.cos(th); yw=R*torch.sin(th)
    return (xi,yi,tr()),(xo,yo,tr()),(xtb,ytb,tr()),(xw,yw,tr())

# ── GradNorm权重更新（阶段1）─────────────────────────────────────────────────
def update_gradnorm(model, loss_tensors, lambdas, loss_init):
    """均衡各任务对最后一层的梯度范数"""
    last_params = list(model.out.parameters())
    grad_norms = {}
    for k in LOSS_KEYS:
        lt = loss_tensors[k]
        if lt.grad_fn is not None:
            gs = torch.autograd.grad(lambdas[k]*lt, last_params,
                                     retain_graph=True, create_graph=False, allow_unused=True)
            nsq = sum(g.norm()**2 for g in gs if g is not None)
            grad_norms[k] = float(nsq.sqrt()) if nsq > 0 else 1e-8
        else:
            grad_norms[k] = 1e-8

    G_avg = np.mean(list(grad_norms.values())) + 1e-10
    r = {k: float(loss_tensors[k]) / (loss_init[k]+1e-10) for k in LOSS_KEYS}
    r_mean = np.mean(list(r.values())) + 1e-10
    r_tilde = {k: r[k]/r_mean for k in LOSS_KEYS}

    for k in LOSS_KEYS:
        G_target = G_avg * (max(r_tilde[k], 1e-6) ** GRADNORM_ALPHA)
        grad_lam = np.sign(grad_norms[k]-G_target) * (grad_norms[k]/(lambdas[k]+1e-10))
        lambdas[k] = float(np.clip(lambdas[k] - GRADNORM_LR*grad_lam,
                                   LAMBDA_RANGE[k][0], LAMBDA_RANGE[k][1]))
    return lambdas

# ── ReLoBRaLo权重更新（阶段2）────────────────────────────────────────────────
def update_relobalo(lambdas, loss_dict, loss_history, epoch):
    """余弦衰减α，ns_y额外×1.5"""
    progress = (epoch - PHASE1_END) / (TOTAL_EPOCHS - PHASE1_END)
    alpha = ALPHA_MIN_P2 + 0.5*(ALPHA_MAX_P2-ALPHA_MIN_P2)*(1+np.cos(np.pi*progress))

    improvement = {}
    for k in LOSS_KEYS:
        if len(loss_history[k]) < LOOKBACK_MIN:
            improvement[k] = 0.0; continue
        lb = random.randint(LOOKBACK_MIN, min(LOOKBACK_MAX, len(loss_history[k])-1))
        L_now = loss_dict[k]; L_past = loss_history[k][-lb]
        improvement[k] = (L_past-L_now) / (abs(L_past)+1e-10)

    mean_imp = np.mean(list(improvement.values())) + 1e-10
    for k in LOSS_KEYS:
        ratio = improvement[k] / mean_imp
        safe  = max(abs(ratio), 1e-6)
        new_lam = lambdas[k]*(safe**(-alpha)) if ratio >= 0 else lambdas[k]*(safe**alpha)
        # ns_y额外惩罚：若ns_y改善慢则进一步提权
        if k == 'ns_y':
            new_lam = min(new_lam * NS_Y_EXTRA, LAMBDA_RANGE[k][1])
        new_lam = float(np.clip(new_lam, LAMBDA_RANGE[k][0], LAMBDA_RANGE[k][1]))
        lambdas[k] = EMA_BETA*lambdas[k] + (1-EMA_BETA)*new_lam
    return lambdas, alpha

# ── 训练 ──────────────────────────────────────────────────────────────────────
def train():
    x_d,y_d,t_d,u_d,v_d,p_d,t_star = load_data()
    model = CylinderPINN().to(device)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=10000, gamma=0.5)

    lambdas = dict(LAMBDA_P0)
    loss_history  = {k: deque(maxlen=HISTORY_SIZE) for k in LOSS_KEYS}
    lambda_history= {k: [] for k in LOSS_KEYS}
    alpha_history = []
    loss_init     = None   # 阶段1开始时记录初始损失

    for epoch in range(TOTAL_EPOCHS):
        opt.zero_grad()

        # ── 前向 ──
        u_p,v_p,p_p = model(x_d,y_d,t_d)
        l_data = torch.mean((u_p-u_d)**2)+torch.mean((v_p-v_d)**2)+torch.mean((p_p-p_d)**2)

        xp,yp,tp = sample_pde()
        lc,lnx,lny = pde_loss(model,xp,yp,tp)

        (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw) = sample_bc()
        ui,vi,_ = model(xi,yi,ti);   l_in   = torch.mean((ui-U_INF)**2+vi**2)
        uo,vo,_ = model(xo,yo,to);   l_out  = torch.mean((uo-U_INF)**2+vo**2)
        utb,vtb,_ = model(xtb,ytb,ttb); l_tb = torch.mean((utb-U_INF)**2+vtb**2)
        uw,vw,_  = model(xw,yw,tw);  l_wall = torch.mean(uw**2+vw**2)
        _,_,pg   = model(torch.tensor([[X_MAX]],device=device),
                         torch.zeros(1,1,device=device), torch.zeros(1,1,device=device))
        l_gauge  = pg**2

        loss_tensors = {
            'data':l_data,'cont':lc,'ns_x':lnx,'ns_y':lny,
            'wall':l_wall,'in':l_in,'tb':l_tb,'out':l_out,'gauge':l_gauge
        }
        loss_vals = {k: float(v) for k,v in loss_tensors.items()}
        for k in LOSS_KEYS: loss_history[k].append(loss_vals[k])

        # ── 阶段判断与权重更新 ──
        if epoch < PHASE0_END:
            # 阶段0：固定权重
            pass

        elif epoch == PHASE0_END:
            # 切换到阶段1：初始化GradNorm权重
            lambdas = dict(LAMBDA_P1_INIT)
            loss_init = {k: loss_vals[k] for k in LOSS_KEYS}
            print(f"\n  [ep{epoch}] >>> 进入阶段1: GradNorm")

        elif epoch < PHASE1_END:
            # 阶段1：GradNorm
            if loss_init is None: loss_init = {k: loss_vals[k] for k in LOSS_KEYS}
            if epoch % GRADNORM_FREQ == 0:
                lambdas = update_gradnorm(model, loss_tensors, lambdas, loss_init)

        elif epoch == PHASE1_END:
            # 切换到阶段2：保留当前lambdas，开始ReLoBRaLo
            print(f"\n  [ep{epoch}] >>> 进入阶段2: ReLoBRaLo (α∈[{ALPHA_MIN_P2},{ALPHA_MAX_P2}], ns_y×{NS_Y_EXTRA})")

        else:
            # 阶段2：ReLoBRaLo
            if epoch % UPDATE_FREQ == 0:
                lambdas, alpha = update_relobalo(lambdas, loss_vals, loss_history, epoch)
                alpha_history.append(alpha)
                for k in LOSS_KEYS: lambda_history[k].append(lambdas[k])

        # ── 合并损失 ──
        loss = sum(lambdas[k]*loss_tensors[k] for k in LOSS_KEYS)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()

        if epoch % 3000 == 0:
            phase = 0 if epoch<PHASE0_END else (1 if epoch<PHASE1_END else 2)
            print(f"  ep{epoch:6d} [P{phase}] | total={loss.item():.3e} "
                  f"| data={loss_vals['data']:.3e} ns_x={loss_vals['ns_x']:.3e} ns_y={loss_vals['ns_y']:.3e} "
                  f"| λ_data={lambdas['data']:.2f} λ_ns_y={lambdas['ns_y']:.2f}")

    path = os.path.join(SAVE_DIR, "cfdbench_curriculum.pth")
    torch.save(model.state_dict(), path)
    print(f"  模型保存 → {path}")
    plot_history(lambda_history, alpha_history, PHASE0_END, PHASE1_END)
    return model, None

# ── 权重演化图 ────────────────────────────────────────────────────────────────
def plot_history(lam_hist, alpha_hist, p0_end, p1_end):
    # 阶段2的步数轴
    steps_p2 = np.arange(1, len(lam_hist['data'])+1)*UPDATE_FREQ + p1_end
    fig, (ax1, ax2) = plt.subplots(2,1,figsize=(10,8))
    colors = plt.cm.tab10(np.linspace(0,1,len(LOSS_KEYS)))
    for k,c in zip(LOSS_KEYS, colors):
        if lam_hist[k]: ax1.plot(steps_p2, lam_hist[k], label=f'λ_{k}', lw=1.2, color=c)
    ax1.axvline(p0_end, color='k', ls='--', lw=0.8, label='P0→P1')
    ax1.axvline(p1_end, color='gray', ls='--', lw=0.8, label='P1→P2')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Weight λ')
    ax1.set_title('Curriculum: Weight Evolution (Phase 2 ReLoBRaLo)')
    ax1.legend(fontsize=8, ncol=2); ax1.grid(alpha=0.3)
    if alpha_hist:
        ax2.plot(steps_p2, alpha_hist, lw=1.5, color='purple')
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('α'); ax2.set_title('Phase 2 α Cosine Decay')
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, 'lambda_history_curriculum.png')
    fig.savefig(path, dpi=200); plt.close(fig)
    print(f"  权重演化图 → {path}")

# ── 后处理 ────────────────────────────────────────────────────────────────────
def ft(arr): return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)
def sc(v):   return torch.tensor([[float(v)]], dtype=torch.float32, device=device)

def query_field(model, t_val, nx=400, ny=160):
    xa=np.linspace(X_MIN,X_MAX,nx); ya=np.linspace(Y_MIN,Y_MAX,ny)
    X,Y=np.meshgrid(xa,ya)
    Xf=ft(X).requires_grad_(True); Yf=ft(Y).requires_grad_(True)
    Tf=torch.full_like(Xf, float(t_val))
    u,v,p=model(Xf,Yf,Tf)
    uy=torch.autograd.grad(u.sum(),Yf,retain_graph=True)[0]
    vx=torch.autograd.grad(v.sum(),Xf)[0]
    U=u.detach().cpu().numpy().reshape(ny,nx); V=v.detach().cpu().numpy().reshape(ny,nx)
    P=p.detach().cpu().numpy().reshape(ny,nx); W=(vx-uy).detach().cpu().numpy().reshape(ny,nx)
    mask=(X**2+Y**2)<R**2
    for arr in (U,V,P,W): arr[mask]=np.nan
    return X,Y,U,V,P,W

def run_analysis(model):
    model.eval()
    print("\n"+"="*54+"\n  结果分析\n"+"="*54)

    X,Y,_,_,_,W = query_field(model, T_MAX)
    lim = min(25, np.nanpercentile(np.abs(W),98))
    fig,ax=plt.subplots(figsize=(14,5))
    cf=ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
    plt.colorbar(cf,ax=ax,label='Vorticity')
    ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
    ax.set_title(f'Vorticity t={T_MAX:.2f}s Re={RE:.0f} (Curriculum)')
    ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR,'vorticity_curriculum.png'),dpi=300); plt.close(fig)

    t_series=np.linspace(0.05,T_MAX,500)
    uA,vA,uB,vB=[],[],[],[]
    with torch.no_grad():
        for ti in t_series:
            ua,va,_=model(sc(0.006),sc(0.006),sc(ti)); ub,vb,_=model(sc(0.072),sc(0.0),sc(ti))
            uA.append(ua.item()); vA.append(va.item()); uB.append(ub.item()); vB.append(vb.item())
    uA,vA,uB,vB=map(np.array,[uA,vA,uB,vB])
    fig,axes=plt.subplots(2,2,figsize=(15,5),sharex=True)
    axes[0,0].plot(t_series,uA,lw=0.9); axes[0,0].set_title('Probe A u')
    axes[1,0].plot(t_series,vA,lw=0.9,color='tomato'); axes[1,0].set_title('Probe A v'); axes[1,0].set_xlabel('t')
    axes[0,1].plot(t_series,uB,lw=0.9); axes[0,1].set_title('Probe B u')
    axes[1,1].plot(t_series,vB,lw=0.9,color='tomato'); axes[1,1].set_title('Probe B v'); axes[1,1].set_xlabel('t')
    fig.suptitle('Probe Signals (Curriculum)'); fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR,'probe_curriculum.png'),dpi=200); plt.close(fig)

    mask=t_series>0.1; v_use=vB[mask]; dt=t_series[1]-t_series[0]; N=len(v_use)
    St=0.0; f_dom=0.0
    if N >= 2:
        yf=fft(v_use-np.mean(v_use)); xf=fftfreq(N,dt); pos=xf>0
        xf_p=xf[pos]; yf_p=np.abs(yf[pos]); f_dom=xf_p[np.argmax(yf_p)]; St=f_dom*D/U_INF
        fig2,ax2=plt.subplots(figsize=(9,4))
        ax2.plot(xf_p,yf_p,lw=1.0)
        ax2.axvline(f_dom,color='tomato',lw=1.5,ls='--',label=f'Peak f={f_dom:.4f} St={St:.4f}')
        ax2.axvline(0.17,color='gray',lw=1.0,ls=':',label='Ref St=0.17')
        ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('Amplitude')
        ax2.set_title('FFT spectrum (Curriculum)'); ax2.set_xlim(0,5.0); ax2.legend()
        fig2.tight_layout()
        fig2.savefig(os.path.join(SAVE_DIR,'fft_curriculum.png'),dpi=200); plt.close(fig2)

    Cd_list,Cl_list=[],[]
    for ti in np.linspace(0.1*T_MAX,T_MAX,5):
        theta=np.linspace(0,2*np.pi,800); nx_arr=np.cos(theta); ny_arr=np.sin(theta)
        xs=torch.tensor((R*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
        ys=torch.tensor((R*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
        u_s,v_s,p_s=model(xs,ys,torch.full((800,1),float(ti),device=device))
        def gg(f,w): return torch.autograd.grad(f.sum(),w,retain_graph=True)[0]
        ux=gg(u_s,xs); uy=gg(u_s,ys); vx=gg(v_s,xs); vy=gg(v_s,ys)
        p_n=p_s.detach().cpu().numpy().ravel()
        ux_n=ux.detach().cpu().numpy().ravel(); uy_n=uy.detach().cpu().numpy().ravel()
        vx_n=vx.detach().cpu().numpy().ravel(); vy_n=vy.detach().cpu().numpy().ravel()
        fx=(-p_n+2*NU*ux_n)*nx_arr+NU*(uy_n+vx_n)*ny_arr
        fy= NU*(uy_n+vx_n)*nx_arr+(-p_n+2*NU*vy_n)*ny_arr
        Cd_list.append(2.0*np.trapezoid(fx,theta)*R)
        Cl_list.append(2.0*np.trapezoid(fy,theta)*R)

    Cd_mean=float(np.mean(np.abs(Cd_list))); Cl_rms=float(np.sqrt(np.mean(np.array(Cl_list)**2)))
    vmax=float(np.max(np.abs(v_use))) if N>=2 else 0.0
    lines=["CFDBench Curriculum PINN 结果报告","="*46,
           f"Cd mean  = {Cd_mean:.4f}", f"Cl_rms   = {Cl_rms:.4f}",
           f"St       = {St:.4f}",      f"v_max    = {vmax:.4f}"]
    for l in lines: print(" ",l)
    rpath=os.path.join(SAVE_DIR,'report_curriculum.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告 → {rpath}\n>>> 分析完成 ✓")

if __name__ == "__main__":
    try:
        model, _ = train()
        run_analysis(model)
        print("\n>>> 任务完成")
    except Exception as e:
        import traceback; print(f"\n>>> 错误: {e}"); traceback.print_exc()
    finally:
        print(">>> 关闭算力实例...")
        os.system("/usr/bin/shutdown")