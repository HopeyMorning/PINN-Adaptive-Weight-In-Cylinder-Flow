"""
V7: Sequential PINN — 每个时间窗口独立子网络 + IC 从上一个窗口采样传递
核心修复：消除 "大 t 衰减到零" 问题。
    - V6 单网络 [0, T] 的天然低损失状态是大 t 时速度趋零
    - V7 每个子网络只覆盖 [T_start, T_end]，IC 强制从上一子网络输出采样
    - 不存在 "遗忘早期时刻" 问题，每段只需学好自己的短区间
输出文件：
    v7_window_0.pth ~ v7_window_5.pth   各窗口模型
    vorticity_v7.png / probe_v7.png / snapshots_v7.png / report_v7.txt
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
print(f">>> V7 Sequential PINN | 设备: {device}")

RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
X_MIN, X_MAX = -10.0, 20.0
Y_MIN, Y_MAX = -10.0, 10.0

# 每个窗口覆盖约 0.5 个脱涡周期（Re=100 周期≈5.9）
WINDOWS = [(0.0, 3.0), (3.0, 6.0), (6.0, 9.0),
           (9.0, 12.0), (12.0, 15.0), (15.0, 18.0)]

# 固定权重
W_NS   = 5.0    # 从1提到5，物理损失要有话语权
W_CONT = 10.0
W_WALL = 100.0  # 从500降到100
W_IN   = 50.0   # 从100降到50
W_IC   = 300.0  # 保持V7的高值，IC传递是顺序PINN的命根
W_OUT  = 10.0
W_TB   = 10.0
W_GAUGE= 1.0

# ══════════════════════════════════════════
# 1. 子网络架构
#    每个 WindowPINN 只负责 [t_start, t_end]
#    t 在窗口内归一化到 [-1, 1]，空间归一化不变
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
        for blk in self.res:
            h = blk(h)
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
    ns   = torch.mean((ut + u*ux + v*uy + px - NU*(uxx+uyy))**2 +
                      (vt + u*vx + v*vy + py - NU*(vxx+vyy))**2)
    return cont, ns


# ══════════════════════════════════════════
# 3. IC 数据生成
#    窗口 0：物理初始条件（均匀来流 + 高斯 v 冲量）
#    窗口 k>0：从上一子网络输出稠密采样
# ══════════════════════════════════════════
def physics_ic(t_val=0.0, N=8000):
    """窗口 0 的物理 IC"""
    x = torch.rand(N, 1)*(X_MAX-X_MIN)+X_MIN
    y = torch.rand(N, 1)*(Y_MAX-Y_MIN)+Y_MIN
    mask = (x**2+y**2) > R**2
    x, y = x[mask].view(-1,1), y[mask].view(-1,1)
    t = torch.full_like(x, t_val)
    u_ref = torch.ones_like(x)*U_INF
    # 强化破缺冲量：幅度 0.8，偏上方
    v_ref = 0.8*torch.exp(-((x-0.5)**2+(y-0.4)**2)/0.15)
    p_ref = torch.zeros_like(x)
    return x, y, t, u_ref, v_ref, p_ref


def model_ic(prev_model, t_val, N_grid=80):
    """
    从上一子网络在 t=t_val 处密集采样，作为当前窗口的 IC。
    N_grid×(N_grid//2) 的规则网格，过滤圆柱内部。
    """
    x_arr = np.linspace(X_MIN, X_MAX, N_grid)
    y_arr = np.linspace(Y_MIN, Y_MAX, N_grid//2)
    Xg, Yg = np.meshgrid(x_arr, y_arr)
    xf, yf = Xg.ravel(), Yg.ravel()
    mask = (xf**2+yf**2) > R**2
    xf, yf = xf[mask], yf[mask]

    Xt = torch.tensor(xf[:,None], dtype=torch.float32, device=device)
    Yt = torch.tensor(yf[:,None], dtype=torch.float32, device=device)
    Tt = torch.full_like(Xt, t_val)

    with torch.no_grad():
        ur, vr, pr = prev_model(Xt, Yt, Tt)

    return Xt, Yt, Tt, ur.detach(), vr.detach(), pr.detach()


# ══════════════════════════════════════════
# 4. 采样（PDE 点 + BC 点，只在当前窗口时间内）
# ══════════════════════════════════════════
def sample_pde(t_start, t_end, N=25000):
    N_near = int(0.7*N)
    xn = torch.rand(N_near,1)*12-2
    yn = torch.rand(N_near,1)*6-3
    tn = torch.rand(N_near,1)*(t_end-t_start)+t_start

    N_far = N-N_near
    xf = torch.rand(N_far,1)*(X_MAX-X_MIN)+X_MIN
    yf = torch.rand(N_far,1)*(Y_MAX-Y_MIN)+Y_MIN
    tf = torch.rand(N_far,1)*(t_end-t_start)+t_start

    xp = torch.cat([xn,xf]); yp = torch.cat([yn,yf]); tp = torch.cat([tn,tf])
    m  = (xp**2+yp**2) > (R+0.1)**2
    xp,yp,tp = xp[m].view(-1,1), yp[m].view(-1,1), tp[m].view(-1,1)

    while len(xp) < 20000:
        xs = torch.rand(5000,1)*12-2
        ys = torch.rand(5000,1)*6-3
        ts = torch.rand(5000,1)*(t_end-t_start)+t_start
        m2 = (xs**2+ys**2) > (R+0.1)**2
        xp = torch.cat([xp, xs[m2].view(-1,1)])
        yp = torch.cat([yp, ys[m2].view(-1,1)])
        tp = torch.cat([tp, ts[m2].view(-1,1)])
    return xp, yp, tp


def sample_bc(t_start, t_end, N=6000):
    def tr():
        return torch.rand(N,1)*(t_end-t_start)+t_start

    xi  = torch.full((N,1), X_MIN);  yi = torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; ti = tr()
    xo  = torch.full((N,1), X_MAX);  yo = torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; to = tr()
    xtb = torch.rand(N,1)*(X_MAX-X_MIN)+X_MIN
    ytb = torch.cat([torch.full((N//2,1),Y_MAX), torch.full((N//2,1),Y_MIN)])
    ttb = tr()
    th  = torch.linspace(0,2*np.pi,N)[:,None]
    xw  = R*torch.cos(th); yw = R*torch.sin(th); tw = tr()
    return (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw)


# ══════════════════════════════════════════
# 5. 单窗口训练
# ══════════════════════════════════════════
def train_window(model, t_start, t_end, ic_data, epochs=12000):
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=6000, T_mult=1, eta_min=1e-6)

    x_ic, y_ic, t_ic, u_ref, v_ref, p_ref = ic_data

    for epoch in range(epochs):
        opt.zero_grad()

        # PDE
        xp,yp,tp = sample_pde(t_start, t_end)
        xp,yp,tp = xp.to(device), yp.to(device), tp.to(device)
        lc, ln   = pde_loss(model, xp, yp, tp)

        # IC（顺序连续性的核心）
        up,vp,pp = model(x_ic, y_ic, t_ic)
        l_ic = (torch.mean((up-u_ref)**2) +
                 10.0 * torch.mean((vp-v_ref)**2) +
                torch.mean((pp-p_ref)**2))

        # BC
        (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw) = sample_bc(t_start, t_end)
        xi,yi,ti = xi.to(device),yi.to(device),ti.to(device)
        xo = xo.to(device).requires_grad_(True)
        yo,to = yo.to(device),to.to(device)
        xtb = xtb.to(device)
        ytb = ytb.to(device).requires_grad_(True)
        ttb = ttb.to(device)
        xw,yw,tw = xw.to(device),yw.to(device),tw.to(device)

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

        # 压力 gauge（窗口起点时刻，远场单点）
        xg = torch.tensor([[-10.]], device=device)
        yg = torch.tensor([[ 0. ]], device=device)
        tg = torch.tensor([[t_start]], device=device)
        _,_,pg = model(xg,yg,tg)
        l_gauge = pg**2

        loss = (W_NS*ln + W_CONT*lc + W_WALL*l_wall +
                W_IN*l_in + W_IC*l_ic +
                W_OUT*l_out + W_TB*l_tb + W_GAUGE*l_gauge)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()

        if epoch % 2000 == 0:
            print(f"    ep{epoch:5d} | loss={loss.item():.3e} "
                  f"| ns={ln.item():.3e} | wall={l_wall.item():.3e} "
                  f"| ic={l_ic.item():.3e}")

    # L-BFGS 精细打磨
    print("    → L-BFGS ...")
    opt_lb = torch.optim.LBFGS(
        model.parameters(), max_iter=200, history_size=50,
        line_search_fn="strong_wolfe")

    def closure():
        opt_lb.zero_grad()
        xp,yp,tp = sample_pde(t_start, t_end)
        xp,yp,tp = xp.to(device),yp.to(device),tp.to(device)
        lc,ln = pde_loss(model,xp,yp,tp)
        up,vp,pp = model(x_ic,y_ic,t_ic)
        l_ic2 = (torch.mean((up-u_ref)**2)+torch.mean((vp-v_ref)**2)+
                 torch.mean((pp-p_ref)**2))
        (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw) = sample_bc(t_start,t_end)
        xi,yi,ti=xi.to(device),yi.to(device),ti.to(device)
        xo=xo.to(device).requires_grad_(True); yo,to=yo.to(device),to.to(device)
        xtb=xtb.to(device); ytb=ytb.to(device).requires_grad_(True); ttb=ttb.to(device)
        xw,yw,tw=xw.to(device),yw.to(device),tw.to(device)
        ui,vi,_=model(xi,yi,ti); l_in=torch.mean((ui-U_INF)**2+vi**2)
        uo,vo,_=model(xo,yo,to)
        l_out=torch.mean(torch.autograd.grad(uo.sum(),xo,create_graph=True)[0]**2+
                         torch.autograd.grad(vo.sum(),xo,create_graph=True)[0]**2)
        utb,vtb,_=model(xtb,ytb,ttb)
        l_tb=torch.mean(torch.autograd.grad(utb.sum(),ytb,create_graph=True)[0]**2+vtb**2)
        uw,vw,_=model(xw,yw,tw); l_wall=torch.mean(uw**2+vw**2)
        _,_,pg=model(torch.tensor([[-10.]],device=device),
                     torch.tensor([[0.]],device=device),
                     torch.tensor([[t_start]],device=device))
        loss=(W_NS*ln+W_CONT*lc+W_WALL*l_wall+W_IN*l_in+
              W_IC*l_ic2+W_OUT*l_out+W_TB*l_tb+W_GAUGE*pg**2)
        loss.backward(); return loss

    opt_lb.step(closure)


# ══════════════════════════════════════════
# 6. 主训练循环
# ══════════════════════════════════════════
def train_all():
    models = []
    for k, (t_start, t_end) in enumerate(WINDOWS):
        print(f"\n{'='*52}")
        print(f">>> 窗口 {k+1}/{len(WINDOWS)}: t ∈ [{t_start}, {t_end}]")
        print(f"{'='*52}")

        model = WindowPINN(t_start, t_end).to(device)

        if k == 0:
            # 物理 IC
            ic_raw = physics_ic(t_val=0.0)
            ic_data = [d.to(device) for d in ic_raw]
        else:
            # 从上一子网络采样 IC
            prev = models[-1]; prev.eval()
            ic_raw = model_ic(prev, t_start)
            ic_data = ic_raw   # 已在 device 上

        train_window(model, t_start, t_end, ic_data)

        # 保存
        path = os.path.join(SAVE_DIR, f"v7_window_{k}.pth")
        torch.save({'state_dict': model.state_dict(),
                    't_start': t_start, 't_end': t_end}, path)
        print(f"    保存 → {path}")

        model.eval()
        models.append(model)

    return models


# ══════════════════════════════════════════
# 7. SequentialPINN 路由器（分析用）
# ══════════════════════════════════════════
class SequentialPINN:
    """根据查询时刻 t 路由到对应子网络"""
    def __init__(self, models):
        self.models  = models
        self.windows = [(m.t_start, m.t_end) for m in models]

    def query(self, x, y, t_val):
        """x, y: (N,1) float32 tensor on device; t_val: scalar float"""
        t_tensor = torch.full_like(x, float(t_val))
        for i, (ts, te) in enumerate(self.windows):
            if t_val <= te + 1e-6:
                return self.models[i](x, y, t_tensor)
        return self.models[-1](x, y, t_tensor)

    @staticmethod
    def load(save_dir):
        models, k = [], 0
        while True:
            path = os.path.join(save_dir, f"v7_window_{k}.pth")
            if not os.path.exists(path):
                break
            ckpt = torch.load(path, map_location=device)
            m = WindowPINN(ckpt['t_start'], ckpt['t_end']).to(device)
            m.load_state_dict(ckpt['state_dict'])
            m.eval(); models.append(m); k += 1
        print(f"  加载 {k} 个子模型完毕")
        return SequentialPINN(models)


# ══════════════════════════════════════════
# 8. 后处理分析
# ══════════════════════════════════════════
def ft(arr):
    return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)

def query_field(spinn, t_val, nx=400, ny=160,
                x_range=(-2,14), y_range=(-4,4)):
    x_arr = np.linspace(*x_range, nx)
    y_arr = np.linspace(*y_range, ny)
    X, Y  = np.meshgrid(x_arr, y_arr)
    Xf = ft(X).requires_grad_(True)
    Yf = ft(Y).requires_grad_(True)
    u, v, p = spinn.query(Xf, Yf, t_val)
    uy = torch.autograd.grad(u.sum(), Yf, retain_graph=True)[0]
    vx = torch.autograd.grad(v.sum(), Xf)[0]
    U = u.detach().cpu().numpy().reshape(ny,nx)
    V = v.detach().cpu().numpy().reshape(ny,nx)
    P = p.detach().cpu().numpy().reshape(ny,nx)
    W = (vx-uy).detach().cpu().numpy().reshape(ny,nx)
    mask = (X**2+Y**2)<R**2
    for arr in (U,V,P,W): arr[mask]=np.nan
    return X, Y, U, V, P, W


def plot_vorticity(spinn, t_val=18.0):
    print(f"  涡量图 t={t_val}...")
    X,Y,_,_,_,W = query_field(spinn, t_val)
    fig,ax = plt.subplots(figsize=(14,5))
    lim = min(2.0, np.nanpercentile(np.abs(W),98))
    cf  = ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
    plt.colorbar(cf,ax=ax,label='Vorticity ω')
    ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
    ax.set_title(f'Vorticity  t={t_val}  Re=100  (V7 Sequential)'); ax.set_aspect('equal')
    ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR,'vorticity_v7.png')
    fig.savefig(path,dpi=300); plt.close(fig); print(f"    → {path}")


def plot_snapshots(spinn, t_list=(3,6,9,12,15,18)):
    print("  涡量快照序列...")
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
    fig.suptitle('Vorticity snapshots  Re=100  V7 Sequential',fontsize=12,y=1.01)
    path = os.path.join(SAVE_DIR,'snapshots_v7.png')
    fig.savefig(path,dpi=200,bbox_inches='tight'); plt.close(fig); print(f"    → {path}")


def plot_probe(spinn):
    print("  探针时间序列...")
    t_series = np.linspace(0.5, 18, 800)
    u_pts, v_pts = [], []
    with torch.no_grad():
        for ti in t_series:
            xq = torch.tensor([[2.0]],dtype=torch.float32,device=device)
            yq = torch.tensor([[0.5]],dtype=torch.float32,device=device)
            u_i,v_i,_ = spinn.query(xq,yq,float(ti))
            u_pts.append(u_i.item()); v_pts.append(v_i.item())
    u_pts,v_pts = np.array(u_pts),np.array(v_pts)

    fig,axes = plt.subplots(2,1,figsize=(12,5),sharex=True)
    axes[0].plot(t_series,u_pts,lw=0.9,color='steelblue',label='u'); axes[0].legend()
    axes[0].set_ylabel('u at (2,0.5)')
    axes[1].plot(t_series,v_pts,lw=0.9,color='tomato',label='v')
    axes[1].axhline(0,color='k',lw=0.4,ls='--'); axes[1].legend()
    axes[1].set_ylabel('v at (2,0.5)'); axes[1].set_xlabel('t')
    fig.suptitle('Probe signal — v 有持续周期振荡 = 涡街正常')
    fig.tight_layout()
    path = os.path.join(SAVE_DIR,'probe_v7.png')
    fig.savefig(path,dpi=200); plt.close(fig); print(f"    → {path}")
    return t_series, v_pts


def compute_Cd_Cl(spinn, t_val, N=800):
    theta  = np.linspace(0,2*np.pi,N)
    nx_arr = np.cos(theta); ny_arr = np.sin(theta)
    xs = torch.tensor((R*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    ys = torch.tensor((R*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    ts = torch.full((N,1),t_val,dtype=torch.float32,device=device)
    u_s,v_s,p_s = spinn.query(xs,ys,t_val)
    def g(f,w): return torch.autograd.grad(f.sum(),w,retain_graph=True)[0]
    ux=g(u_s,xs); uy=g(u_s,ys); vx=g(v_s,xs); vy=g(v_s,ys)
    p_n  = p_s.detach().cpu().numpy().ravel()
    ux_n = ux.detach().cpu().numpy().ravel(); uy_n = uy.detach().cpu().numpy().ravel()
    vx_n = vx.detach().cpu().numpy().ravel(); vy_n = vy.detach().cpu().numpy().ravel()
    fx = (-p_n+2*NU*ux_n)*nx_arr + NU*(uy_n+vx_n)*ny_arr
    fy =  NU*(uy_n+vx_n)*nx_arr  + (-p_n+2*NU*vy_n)*ny_arr
    Cd = 2.0*np.trapezoid(fx,theta)*R
    Cl = 2.0*np.trapezoid(fy,theta)*R
    return Cd, Cl


def run_analysis(spinn):
    print("\n" + "="*52)
    print("  开始完整后处理分析 (V7)")
    print("="*52)

    plot_vorticity(spinn)
    plot_snapshots(spinn)
    t_series, v_pts = plot_probe(spinn)

    print("  计算量化指标...")
    # 多时刻 Cd/Cl 均值（t=15~18 取 6 点）
    Cd_list, Cl_list = [], []
    for ti in np.linspace(15, 18, 6):
        cd,cl = compute_Cd_Cl(spinn, ti)
        Cd_list.append(cd); Cl_list.append(cl)
    Cd_mean = float(np.mean(np.abs(Cd_list)))
    Cl_rms  = float(np.sqrt(np.mean(np.array(Cl_list)**2)))

    # St（只用 t>12 的稳定段）
    mask   = t_series > 12.0
    v_use  = v_pts[mask]
    dt     = t_series[1]-t_series[0]
    yf     = fft(v_use - np.mean(v_use))
    xf     = fftfreq(len(v_use), dt)
    pos    = xf > 0
    f_dom  = xf[pos][np.argmax(np.abs(yf[:len(v_use)//2]))]
    St     = f_dom * D / U_INF
    v_max  = float(np.max(np.abs(v_use)))

    lines = [
        "V7 Sequential PINN — 后处理报告",
        "="*46,
        f"Cd mean (t=15~18)  = {Cd_mean:.4f}   (期望 1.0~1.4)",
        f"Cl_rms (t=15~18)   = {Cl_rms:.4f}   (期望 0.1~0.5)",
        f"Strouhal  St       = {St:.4f}   (期望 0.16~0.20)",
        f"Dominant freq f    = {f_dom:.4f} Hz",
        f"Probe v_max(t>12)  = {v_max:.4f}   (>0.1 = 涡街存在)",
    ]
    for l in lines: print(" ", l)
    rpath = os.path.join(SAVE_DIR,'report_v7.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告 → {rpath}")
    print(">>> 后处理完毕 ✓")


# ══════════════════════════════════════════
# 9. 入口
# ══════════════════════════════════════════
if __name__ == "__main__":
    import sys
    analysis_only = ("--analysis" in sys.argv)

    if analysis_only:
        # 只做后处理，跳过训练
        print(">>> 仅后处理模式，加载已有模型...")
        spinn = SequentialPINN.load(SAVE_DIR)
    else:
        models = train_all()
        spinn  = SequentialPINN(models)

    run_analysis(spinn)
    print("\n>>> 全部完成，关闭实例...")
    if not analysis_only:
        os.system("/usr/bin/shutdown")
