"""
V9: Sequential PINN — 修复权重失衡（根本原因）+ 细节优化
核心诊断：
    V8 中 W_IC=300, W_NS=5，IC 贡献的 loss 是 NS 的 4 倍。
    网络优先满足 IC 而不是 NS，窗口1自己就把近尾流压成错误解，
    后续窗口通过 IC 传递继承并放大这个错误。

V9 修复（7处）：
  修复1：翻转权重比，让 NS 主导（分窗口动态IC权重）
  修复2：加密近尾流 PDE 采样（核心区40%，总点数30000）
  修复3：加远场速度锚（x=-8 处 u≈1, v≈0）
  修复4：优化器 lr 改为 3e-4
  修复5：去掉 L-BFGS 整段
  修复6：远场锚加 v=0 约束
  修复7：sample_pde 核心区比例 30%→40%，总点数 25000→30000
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from scipy.fft import fft, fftfreq

# ══════════════════════════════════════════
# 0. 全局设置
# ══════════════════════════════════════════
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/autodl-tmp/PINN_Study"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f">>> V9 | 设备: {device}")

RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
X_MIN, X_MAX = -10.0, 20.0
Y_MIN, Y_MAX = -10.0, 10.0

WINDOWS = [
    (0.0,  4.5),
    (4.5,  9.0),
    (9.0,  13.5),
    (13.5, 18.0),
]

# ── 修复1：翻转权重比 + 分窗口动态IC权重 ──
W_NS    = 20.0   # V8: 5  → 提高4倍，物理方程主导
W_CONT  = 20.0   # V8: 10 → 同步提高
W_WALL  = 50.0    # V8: 200 → 降到50，避免压过NS
W_IN    = 50.0    # V8: 100 → 降到50
W_IC_W0 = 100.0   # 窗口0专用：物理初始条件，需要保证t=0状态正确
W_IC_WN = 30.0    # 后续窗口：仅需平滑衔接，大幅降低权重
W_OUT   = 10.0
W_TB    = 10.0
W_GAUGE = 5.0    # V8: 1 → 稍微加强压力参考
W_FF    = 20.0   # 新增：远场速度锚（x=-8, u≈1, v≈0）

# ══════════════════════════════════════════
# 1. 子网络
# ══════════════════════════════════════════
class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.l1  = nn.Linear(h, h)
        self.l2  = nn.Linear(h, h)
        self.act = nn.Tanh()
    def forward(self, x):
        return x + self.act(self.l2(self.act(self.l1(x))))


class WindowPINN(nn.Module):
    def __init__(self, t_start, t_end, n_blocks=6, hidden=128):
        super().__init__()
        self.t_start = float(t_start)
        self.t_end   = float(t_end)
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
        tn = 2*(t - self.t_start)/(self.t_end - self.t_start) - 1
        h  = self.inp(torch.cat([xn, yn, tn], dim=1))
        for blk in self.res: h = blk(h)
        o = self.out(h)
        return o[:,0:1], o[:,1:2], o[:,2:3]


# ══════════════════════════════════════════
# 2. 物理残差
# ══════════════════════════════════════════
def pde_loss(model, x, y, t):
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    t = t.requires_grad_(True)
    u, v, p = model(x, y, t)
    def g(f, w):
        return torch.autograd.grad(f.sum(), w, create_graph=True, retain_graph=True)[0]
    ux,uy,ut = g(u,x),g(u,y),g(u,t)
    vx,vy,vt = g(v,x),g(v,y),g(v,t)
    px,py    = g(p,x),g(p,y)
    uxx,uyy  = g(ux,x),g(uy,y)
    vxx,vyy  = g(vx,x),g(vy,y)
    cont = torch.mean((ux + vy)**2)
    ns   = torch.mean(
        (ut + u*ux + v*uy + px - NU*(uxx+uyy))**2 +
        (vt + u*vx + v*vy + py - NU*(vxx+vyy))**2)
    return cont, ns


# ══════════════════════════════════════════
# 3. IC 数据生成
# ══════════════════════════════════════════
def physics_ic(N=8000):
    x = torch.rand(N,1)*(X_MAX-X_MIN)+X_MIN
    y = torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN
    m = (x**2+y**2) > R**2
    x, y = x[m].view(-1,1), y[m].view(-1,1)
    t    = torch.zeros_like(x)
    u_r  = torch.ones_like(x)*U_INF
    v_r  = 0.8 * torch.exp(-((x-0.5)**2+(y-0.4)**2)/0.15)
    p_r  = torch.zeros_like(x)
    return x, y, t, u_r, v_r, p_r


def model_ic(prev_model, t_val, N_grid=120):
    x_arr = np.linspace(X_MIN, X_MAX, N_grid)
    y_arr = np.linspace(Y_MIN, Y_MAX, N_grid//2)
    Xg, Yg = np.meshgrid(x_arr, y_arr)
    xf, yf = Xg.ravel(), Yg.ravel()
    mask   = (xf**2+yf**2) > R**2
    xf, yf = xf[mask], yf[mask]
    Xt = torch.tensor(xf[:,None], dtype=torch.float32, device=device)
    Yt = torch.tensor(yf[:,None], dtype=torch.float32, device=device)
    Tt = torch.full_like(Xt, float(t_val))
    with torch.no_grad():
        ur, vr, pr = prev_model(Xt, Yt, Tt)
    return Xt, Yt, Tt, ur.detach(), vr.detach(), pr.detach()


# ══════════════════════════════════════════
# 4. 采样
#    修复7：核心区比例 30%→40%，总点数 25000→30000
# ══════════════════════════════════════════
def sample_pde(t_start, t_end, N=30000):
    # 远场点（20%）
    N_far  = int(0.20 * N)
    xf = torch.rand(N_far,1)*(X_MAX-X_MIN)+X_MIN
    yf = torch.rand(N_far,1)*(Y_MAX-Y_MIN)+Y_MIN
    tf = torch.rand(N_far,1)*(t_end-t_start)+t_start

    # 中场点（40%）：x∈[-2,10], y∈[-3,3]
    N_mid  = int(0.40 * N)
    xm = torch.rand(N_mid,1)*12-2
    ym = torch.rand(N_mid,1)*6-3
    tm = torch.rand(N_mid,1)*(t_end-t_start)+t_start

    # 近尾流点（40%）：x∈[0.5,4], y∈[-1.5,1.5] ← 修复7
    N_near = N - N_far - N_mid
    xn = torch.rand(N_near,1)*3.5 + 0.5   # x∈[0.5, 4.0]
    yn = torch.rand(N_near,1)*3.0 - 1.5   # y∈[-1.5, 1.5]
    tn = torch.rand(N_near,1)*(t_end-t_start)+t_start

    xp = torch.cat([xf,xm,xn]); yp = torch.cat([yf,ym,yn]); tp = torch.cat([tf,tm,tn])
    m  = (xp**2+yp**2) > (R+0.05)**2  # 安全边距略微缩小，让更多近壁点参与
    xp,yp,tp = xp[m].view(-1,1), yp[m].view(-1,1), tp[m].view(-1,1)

    while len(xp) < 25000:
        xs = torch.rand(5000,1)*3.5+0.5
        ys = torch.rand(5000,1)*3.0-1.5
        ts = torch.rand(5000,1)*(t_end-t_start)+t_start
        m2 = (xs**2+ys**2) > (R+0.05)**2
        xp = torch.cat([xp, xs[m2].view(-1,1)])
        yp = torch.cat([yp, ys[m2].view(-1,1)])
        tp = torch.cat([tp, ts[m2].view(-1,1)])
    return xp, yp, tp


def sample_bc(t_start, t_end, N=6000):
    def tr(): return torch.rand(N,1)*(t_end-t_start)+t_start
    xi  = torch.full((N,1),X_MIN); yi=torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; ti=tr()
    xo  = torch.full((N,1),X_MAX); yo=torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; to=tr()
    xtb = torch.rand(N,1)*(X_MAX-X_MIN)+X_MIN
    ytb = torch.cat([torch.full((N//2,1),Y_MAX),torch.full((N//2,1),Y_MIN)])
    ttb = tr()
    th  = torch.linspace(0,2*np.pi,N)[:,None]
    xw  = R*torch.cos(th); yw=R*torch.sin(th); tw=tr()
    return (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw)


# ══════════════════════════════════════════
# 5. 单窗口训练
#    修复2：train_window 签名加 is_first 参数
#    修复4：优化器 lr 改为 3e-4
#    修复5：去掉 L-BFGS 整段
# ══════════════════════════════════════════
def train_window(model, t_start, t_end, ic_data, epochs=16000, is_first=False):
    # 修复2：分窗口动态选择IC权重
    W_IC = W_IC_W0 if is_first else W_IC_WN

    # 修复4：优化器 lr 改为 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    # StepLR：单调衰减，无重启
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5000, gamma=0.5)

    x_ic, y_ic, t_ic, u_ref, v_ref, p_ref = ic_data

    for epoch in range(epochs):
        opt.zero_grad()

        # PDE（修复7：加密近尾流区）
        xp,yp,tp = sample_pde(t_start, t_end)
        xp,yp,tp = xp.to(device), yp.to(device), tp.to(device)
        lc, ln   = pde_loss(model, xp, yp, tp)

        # IC（修复2：使用动态 W_IC，v分量×10）
        up,vp,pp = model(x_ic, y_ic, t_ic)
        l_ic = (torch.mean((up-u_ref)**2)
              + 10.0 * torch.mean((vp-v_ref)**2)
              + torch.mean((pp-p_ref)**2))

        # BC
        (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw) = sample_bc(t_start,t_end)
        xi,yi,ti   = xi.to(device),yi.to(device),ti.to(device)
        xo         = xo.to(device).requires_grad_(True)
        yo,to      = yo.to(device),to.to(device)
        xtb        = xtb.to(device)
        ytb        = ytb.to(device).requires_grad_(True)
        ttb        = ttb.to(device)
        xw,yw,tw   = xw.to(device),yw.to(device),tw.to(device)

        ui,vi,_  = model(xi,yi,ti)
        l_in     = torch.mean((ui-U_INF)**2 + vi**2)

        uo,vo,_  = model(xo,yo,to)
        l_out    = torch.mean(
            torch.autograd.grad(uo.sum(),xo,create_graph=True)[0]**2 +
            torch.autograd.grad(vo.sum(),xo,create_graph=True)[0]**2)

        utb,vtb,_ = model(xtb,ytb,ttb)
        l_tb      = torch.mean(
            torch.autograd.grad(utb.sum(),ytb,create_graph=True)[0]**2 + vtb**2)

        uw,vw,_  = model(xw,yw,tw)
        l_wall   = torch.mean(uw**2 + vw**2)

        # 压力 gauge
        xg = torch.tensor([[-10.]], device=device)
        yg = torch.tensor([[  0.]], device=device)
        tg = torch.tensor([[t_start]], device=device)
        _,_,pg = model(xg,yg,tg)
        l_gauge = pg**2

        # 修复3+6：远场速度锚（x=-8 处 u≈1, v≈0）
        N_ff  = 500
        x_ff  = torch.full((N_ff,1), -8.0, device=device)
        # 修复6：y_ff 用 linspace 均匀采样
        y_ff  = torch.linspace(Y_MIN, Y_MAX, N_ff)[:,None].to(device)
        t_ff  = torch.rand(N_ff,1)*(t_end-t_start)+t_start; t_ff=t_ff.to(device)
        # 修复6：同时计算 u_ff 和 v_ff
        u_ff, v_ff, _ = model(x_ff, y_ff, t_ff)
        l_ff  = torch.mean((u_ff - U_INF)**2 + v_ff**2)

        loss = (W_NS*ln     + W_CONT*lc   + W_WALL*l_wall +
                W_IN*l_in   + W_IC*l_ic   +
                W_OUT*l_out + W_TB*l_tb   + W_GAUGE*l_gauge +
                W_FF*l_ff)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()

        if epoch % 2000 == 0:
            print(f"    ep{epoch:6d} | loss={loss.item():.3e} "
                  f"| ns={ln.item():.3e} | wall={l_wall.item():.3e} "
                  f"| ic={l_ic.item():.3e} | ff={l_ff.item():.3e}")

    # 修复5：直接删除 L-BFGS 整段


# ══════════════════════════════════════════
# 6. 主训练循环
#    修复3：调用时传 is_first 参数
# ══════════════════════════════════════════
def train_all():
    models = []
    for k, (t_start, t_end) in enumerate(WINDOWS):
        print(f"\n{'='*54}")
        print(f">>> 窗口 {k+1}/{len(WINDOWS)}: t ∈ [{t_start}, {t_end}]")
        print(f"{'='*54}")

        model = WindowPINN(t_start, t_end).to(device)

        if k == 0:
            ic_data = [d.to(device) for d in physics_ic()]
        else:
            prev = models[-1]; prev.eval()
            ic_data = model_ic(prev, t_start)

        # 修复3：调用时传 is_first=(k==0)
        train_window(model, t_start, t_end, ic_data, is_first=(k==0))

        path = os.path.join(SAVE_DIR, f"v9_window_{k}.pth")
        torch.save({'state_dict': model.state_dict(),
                    't_start': t_start, 't_end': t_end}, path)
        print(f"    保存 → {path}")
        model.eval(); models.append(model)

    return models


# ══════════════════════════════════════════
# 7. SequentialPINN 路由器
# ══════════════════════════════════════════
class SequentialPINN:
    def __init__(self, models):
        self.models  = models
        self.windows = [(m.t_start, m.t_end) for m in models]

    def query(self, x, y, t_val):
        t_tensor = torch.full_like(x, float(t_val))
        for i, (ts, te) in enumerate(self.windows):
            if t_val <= te + 1e-6:
                return self.models[i](x, y, t_tensor)
        return self.models[-1](x, y, t_tensor)

    @staticmethod
    def load(save_dir, prefix="v9"):
        models, k = [], 0
        while True:
            path = os.path.join(save_dir, f"{prefix}_window_{k}.pth")
            if not os.path.exists(path): break
            ckpt = torch.load(path, map_location=device)
            m = WindowPINN(ckpt['t_start'], ckpt['t_end']).to(device)
            m.load_state_dict(ckpt['state_dict'])
            m.eval(); models.append(m); k += 1
        print(f"  加载 {k} 个子模型完毕")
        return SequentialPINN(models)


# ══════════════════════════════════════════
# 8. 后处理
# ══════════════════════════════════════════
def ft(arr):
    return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)


def query_field(spinn, t_val, nx=400, ny=160,
                x_range=(-2,14), y_range=(-4,4)):
    x_arr = np.linspace(*x_range, nx); y_arr = np.linspace(*y_range, ny)
    X, Y  = np.meshgrid(x_arr, y_arr)
    Xf = ft(X).requires_grad_(True); Yf = ft(Y).requires_grad_(True)
    u, v, p = spinn.query(Xf, Yf, t_val)
    uy = torch.autograd.grad(u.sum(), Yf, retain_graph=True)[0]
    vx = torch.autograd.grad(v.sum(), Xf)[0]
    U=u.detach().cpu().numpy().reshape(ny,nx)
    V=v.detach().cpu().numpy().reshape(ny,nx)
    P=p.detach().cpu().numpy().reshape(ny,nx)
    W=(vx-uy).detach().cpu().numpy().reshape(ny,nx)
    mask=(X**2+Y**2)<R**2
    for arr in (U,V,P,W): arr[mask]=np.nan
    return X, Y, U, V, P, W


def plot_vorticity(spinn, t_val=18.0):
    print(f"  涡量图 t={t_val}...")
    X,Y,_,_,_,W = query_field(spinn, t_val)
    fig,ax = plt.subplots(figsize=(14,5))
    lim = min(2.5, np.nanpercentile(np.abs(W),98))
    cf  = ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
    plt.colorbar(cf,ax=ax,label='Vorticity ω')
    ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
    ax.set_title(f'Vorticity  t={t_val}  Re=100  (V9)'); ax.set_aspect('equal')
    ax.set_xlabel('x/D'); ax.set_ylabel('y/D'); fig.tight_layout()
    path = os.path.join(SAVE_DIR,'vorticity_v9.png')
    fig.savefig(path,dpi=300); plt.close(fig); print(f"    → {path}")


def plot_snapshots(spinn, t_list=(3,6,9,12,15,18)):
    print("  涡量快照...")
    fig = plt.figure(figsize=(16, 2.8*len(t_list)))
    gs  = gridspec.GridSpec(len(t_list),1,hspace=0.5)
    for i,tv in enumerate(t_list):
        X,Y,_,_,_,W = query_field(spinn,tv,nx=350,ny=140)
        ax  = fig.add_subplot(gs[i])
        lim = min(2.5,np.nanpercentile(np.abs(W),98))
        cf  = ax.contourf(X,Y,W,levels=80,cmap='RdBu_r',vmin=-lim,vmax=lim)
        plt.colorbar(cf,ax=ax,shrink=0.85,pad=0.01)
        ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
        ax.set_title(f't = {tv}',fontsize=10); ax.set_aspect('equal')
        ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    fig.suptitle('Vorticity snapshots  Re=100  V9',fontsize=12,y=1.01)
    path = os.path.join(SAVE_DIR,'snapshots_v9.png')
    fig.savefig(path,dpi=200,bbox_inches='tight'); plt.close(fig); print(f"    → {path}")


def plot_probe(spinn):
    print("  探针...")
    t_series = np.linspace(0.5, 18, 1000)
    u_pts, v_pts = [], []
    with torch.no_grad():
        for ti in t_series:
            xq=torch.tensor([[2.0]],dtype=torch.float32,device=device)
            yq=torch.tensor([[0.5]],dtype=torch.float32,device=device)
            u_i,v_i,_ = spinn.query(xq,yq,float(ti))
            u_pts.append(u_i.item()); v_pts.append(v_i.item())
    u_pts,v_pts = np.array(u_pts),np.array(v_pts)

    fig,axes = plt.subplots(2,1,figsize=(13,5),sharex=True)
    axes[0].plot(t_series,u_pts,lw=0.9,color='steelblue',label='u')
    axes[1].plot(t_series,v_pts,lw=0.9,color='tomato',label='v')
    axes[1].axhline(0,color='k',lw=0.4,ls='--')
    for ax in axes:
        for ts,_ in WINDOWS[1:]:
            ax.axvline(ts,color='gray',lw=0.6,ls=':',alpha=0.7)
        ax.legend(loc='upper right')
    axes[0].set_ylabel('u  at  (2, 0.5)')
    axes[1].set_ylabel('v  at  (2, 0.5)'); axes[1].set_xlabel('t')
    axes[0].axhline(0.5,color='green',lw=0.6,ls='--',alpha=0.5,label='u≈0.5 ref')
    fig.suptitle('Probe  (u 应在 0.4~0.8 附近振荡，v 应持续正弦)')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR,'probe_v9.png')
    fig.savefig(path,dpi=200); plt.close(fig); print(f"    → {path}")
    return t_series, v_pts


def compute_Cd_Cl(spinn, t_val, N=800):
    theta  = np.linspace(0,2*np.pi,N)
    nx_arr = np.cos(theta); ny_arr = np.sin(theta)
    xs=torch.tensor((R*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    ys=torch.tensor((R*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    u_s,v_s,p_s = spinn.query(xs,ys,float(t_val))
    def g(f,w): return torch.autograd.grad(f.sum(),w,retain_graph=True)[0]
    ux=g(u_s,xs); uy=g(u_s,ys); vx=g(v_s,xs); vy=g(v_s,ys)
    p_n=p_s.detach().cpu().numpy().ravel()
    ux_n=ux.detach().cpu().numpy().ravel(); uy_n=uy.detach().cpu().numpy().ravel()
    vx_n=vx.detach().cpu().numpy().ravel(); vy_n=vy.detach().cpu().numpy().ravel()
    fx=(-p_n+2*NU*ux_n)*nx_arr + NU*(uy_n+vx_n)*ny_arr
    fy= NU*(uy_n+vx_n)*nx_arr  + (-p_n+2*NU*vy_n)*ny_arr
    Cd=2.0*np.trapezoid(fx,theta)*R
    Cl=2.0*np.trapezoid(fy,theta)*R
    return Cd, Cl


def run_analysis(spinn):
    print("\n"+"="*54)
    print("  完整后处理 (V9)"); print("="*54)
    plot_vorticity(spinn)
    plot_snapshots(spinn)
    t_series, v_pts = plot_probe(spinn)

    print("  计算指标...")
    Cd_list,Cl_list=[],[]
    for ti in np.linspace(15,18,7):
        cd,cl=compute_Cd_Cl(spinn,ti)
        Cd_list.append(cd); Cl_list.append(cl)
    Cd_mean=float(np.mean(np.abs(Cd_list)))
    Cl_rms =float(np.sqrt(np.mean(np.array(Cl_list)**2)))

    mask  = t_series > 13.0
    v_use = v_pts[mask]
    dt    = t_series[1]-t_series[0]
    yf    = fft(v_use-np.mean(v_use))
    xf    = fftfreq(len(v_use),dt)
    pos   = xf > 0
    f_dom = xf[pos][np.argmax(np.abs(yf[:len(v_use)//2]))]
    St    = f_dom*D/U_INF
    v_max = float(np.max(np.abs(v_use)))

    lines=[
        "V9 Sequential PINN — 后处理报告",
        "="*46,
        f"Cd mean (t=15~18)  = {Cd_mean:.4f}   (期望 1.0~1.4)",
        f"Cl_rms (t=15~18)   = {Cl_rms:.4f}   (期望 0.1~0.5)",
        f"Strouhal  St       = {St:.4f}   (期望 0.16~0.20)",
        f"Dominant freq f    = {f_dom:.4f} Hz",
        f"Probe v_max(t>13)  = {v_max:.4f}   (>0.1 = 涡街存在)",
        "",
        "权重配置（V9 修复权重失衡）：",
        f"  W_NS={W_NS}, W_CONT={W_CONT}, W_WALL={W_WALL}",
        f"  W_IN={W_IN}, W_IC_W0={W_IC_W0}, W_IC_WN={W_IC_WN}, W_FF={W_FF}",
    ]
    for l in lines: print(" ",l)
    rpath=os.path.join(SAVE_DIR,'report_v9.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告 → {rpath}"); print(">>> 后处理完毕 ✓")


# ══════════════════════════════════════════
# 9. 入口
# ══════════════════════════════════════════
if __name__ == "__main__":
    import sys
    if "--analysis" in sys.argv:
        print(">>> 仅后处理模式...")
        spinn = SequentialPINN.load(SAVE_DIR, prefix="v9")
    else:
        models = train_all()
        spinn  = SequentialPINN(models)

    run_analysis(spinn)
    if "--analysis" not in sys.argv:
        print("\n>>> 全部完成，关闭实例...")
        os.system("/usr/bin/shutdown")
