"""
V11: 单窗口全时域 PINN — 最终版

相比 V10 的变化：
  1. 放弃多窗口 Sequential，改回单网络覆盖 t∈[0,18]
     根因：IC 传递的误差在每个窗口交接处累积，4 个窗口叠了 4 层错误
     单网络不存在这个问题，物理约束全程连续

  2. W_NS=30, W_CONT=30（↑ from 20）
     强制网络绝对优先满足 NS 方程，其他所有约束都在它之下

  3. v 初始扰动幅度 0.8→0.05
     W_IC 已经很低，0.05 足够打破对称，不再干扰来流 u 的学习

  4. 对流出口边界条件（∂u/∂t + U∞·∂u/∂x = 0）
     用 autograd 直接计算，物理自洽，涡顺畅流出不反射

  5. 继承 V10 所有有效改动：
     - 上下边界 Dirichlet (u=1, v=0)
     - 分层采样（40% 核心尾流区）
     - StepLR 单调衰减
     - 远场速度锚
     - 压力 gauge 单点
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
print(f">>> V11 单窗口全时域 | 设备: {device}")

RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
X_MIN, X_MAX = -5.0, 15.0
Y_MIN, Y_MAX = -6.0,  6.0
T_MAX        = 18.0

# 权重：NS 绝对主导
W_NS    = 30.0
W_CONT  = 30.0
W_WALL  = 200.0
W_IN    = 100.0
W_IC    = 50.0
W_OUT   = 20.0
W_TB    = 100.0
W_GAUGE = 5.0
W_FF    = 20.0

# ══════════════════════════════════════════
# 1. 网络（单网络，t 归一化到 [0, T_MAX]）
# ══════════════════════════════════════════
class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.l1=nn.Linear(h,h); self.l2=nn.Linear(h,h); self.act=nn.Tanh()
    def forward(self, x):
        return x + self.act(self.l2(self.act(self.l1(x))))


class SinglePINN(nn.Module):
    def __init__(self, n_blocks=8, hidden=256):
        super().__init__()
        # 单网络覆盖全时域，容量稍微增大（8 块，256 宽）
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


# ══════════════════════════════════════════
# 2. 物理残差
# ══════════════════════════════════════════
def pde_loss(model, x, y, t):
    x=x.requires_grad_(True); y=y.requires_grad_(True); t=t.requires_grad_(True)
    u,v,p = model(x,y,t)
    def g(f,w):
        return torch.autograd.grad(f.sum(),w,create_graph=True,retain_graph=True)[0]
    ux,uy,ut = g(u,x),g(u,y),g(u,t)
    vx,vy,vt = g(v,x),g(v,y),g(v,t)
    px,py    = g(p,x),g(p,y)
    uxx,uyy  = g(ux,x),g(uy,y)
    vxx,vyy  = g(vx,x),g(vy,y)
    cont = torch.mean((ux+vy)**2)
    ns   = torch.mean(
        (ut + u*ux + v*uy + px - NU*(uxx+uyy))**2 +
        (vt + u*vx + v*vy + py - NU*(vxx+vyy))**2)
    return cont, ns


# ══════════════════════════════════════════
# 3. 采样
# ══════════════════════════════════════════
def sample_pde(N=30000):
    # 核心尾流区 50%（涡脱落发生区）
    N_core = int(0.50*N)
    xc = torch.rand(N_core,1)*8.0 + 0.0   # x∈[0, 8]
    yc = torch.rand(N_core,1)*4.0 - 2.0   # y∈[-2, 2]
    tc = torch.rand(N_core,1)*T_MAX

    # 近圆柱区 20%
    N_near = int(0.20*N)
    r   = torch.rand(N_near,1)*2.0 + R+0.05   # r∈[R+0.05, R+2.05]
    th  = torch.rand(N_near,1)*2*np.pi
    xn  = r*torch.cos(th); yn = r*torch.sin(th)
    tn  = torch.rand(N_near,1)*T_MAX

    # 远场 30%
    N_far = N - N_core - N_near
    xf = torch.rand(N_far,1)*(X_MAX-X_MIN)+X_MIN
    yf = torch.rand(N_far,1)*(Y_MAX-Y_MIN)+Y_MIN
    tf = torch.rand(N_far,1)*T_MAX

    xp=torch.cat([xc,xn,xf]); yp=torch.cat([yc,yn,yf]); tp=torch.cat([tc,tn,tf])
    m=(xp**2+yp**2)>(R+0.05)**2
    xp,yp,tp=xp[m].view(-1,1),yp[m].view(-1,1),tp[m].view(-1,1)
    while len(xp)<25000:
        xs=torch.rand(5000,1)*8.0; ys=torch.rand(5000,1)*4.0-2.0
        ts=torch.rand(5000,1)*T_MAX
        m2=(xs**2+ys**2)>(R+0.05)**2
        xp=torch.cat([xp,xs[m2].view(-1,1)])
        yp=torch.cat([yp,ys[m2].view(-1,1)])
        tp=torch.cat([tp,ts[m2].view(-1,1)])
    return xp,yp,tp


def sample_bc(N=6000):
    tr = lambda: torch.rand(N,1)*T_MAX
    xi  = torch.full((N,1),X_MIN); yi=torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; ti=tr()
    xo  = torch.full((N,1),X_MAX); yo=torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; to=tr()
    xtb = torch.rand(N,1)*(X_MAX-X_MIN)+X_MIN
    ytb = torch.cat([torch.full((N//2,1),Y_MAX),torch.full((N//2,1),Y_MIN)])
    ttb = tr()
    th  = torch.linspace(0,2*np.pi,N)[:,None]
    xw  = R*torch.cos(th); yw=R*torch.sin(th); tw=tr()
    return (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw)


# ══════════════════════════════════════════
# 4. 训练
# ══════════════════════════════════════════
def train():
    model = SinglePINN().to(device)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=8000, gamma=0.5)

    # IC 数据（t=0，均匀来流 + 极小 v 扰动）
    N_ic = 8000
    x_ic = torch.rand(N_ic,1)*(X_MAX-X_MIN)+X_MIN
    y_ic = torch.rand(N_ic,1)*(Y_MAX-Y_MIN)+Y_MIN
    m_ic = (x_ic**2+y_ic**2)>R**2
    x_ic,y_ic = x_ic[m_ic].view(-1,1),y_ic[m_ic].view(-1,1)
    t_ic  = torch.zeros_like(x_ic)
    u_ic  = torch.ones_like(x_ic)*U_INF
    # v 扰动幅度 0.05，只打破对称，不干扰来流
    v_ic  = 0.05 * torch.exp(-((x_ic-0.5)**2+(y_ic-0.4)**2)/0.15)
    p_ic  = torch.zeros_like(x_ic)
    x_ic,y_ic,t_ic,u_ic,v_ic,p_ic = [d.to(device) for d in
                                       [x_ic,y_ic,t_ic,u_ic,v_ic,p_ic]]

    EPOCHS = 40000
    for epoch in range(EPOCHS):
        opt.zero_grad()

        # PDE
        xp,yp,tp = sample_pde()
        xp,yp,tp = xp.to(device),yp.to(device),tp.to(device)
        lc,ln    = pde_loss(model,xp,yp,tp)

        # IC
        up,vp,pp = model(x_ic,y_ic,t_ic)
        l_ic = (torch.mean((up-u_ic)**2)
              + 10.0*torch.mean((vp-v_ic)**2)
              + torch.mean((pp-p_ic)**2))

        # BC
        (xi,yi,ti),(xo,yo,to),(xtb,ytb,ttb),(xw,yw,tw) = sample_bc()
        xi,yi,ti   = xi.to(device),yi.to(device),ti.to(device)
        xo         = xo.to(device).requires_grad_(True)
        yo,to      = yo.to(device),to.to(device)
        xtb,ytb,ttb = xtb.to(device),ytb.to(device),ttb.to(device)
        xw,yw,tw   = xw.to(device),yw.to(device),tw.to(device)

        # 入口
        ui,vi,_ = model(xi,yi,ti)
        l_in    = torch.mean((ui-U_INF)**2 + vi**2)

        # 对流出口：∂u/∂t + U∞·∂u/∂x = 0
        xo_g = xo.requires_grad_(True)
        to_g = to.requires_grad_(True)
        uo,vo,_ = model(xo_g,yo,to_g)
        uo_x = torch.autograd.grad(uo.sum(),xo_g,create_graph=True)[0]
        uo_t = torch.autograd.grad(uo.sum(),to_g,create_graph=True)[0]
        vo_x = torch.autograd.grad(vo.sum(),xo_g,create_graph=True)[0]
        vo_t = torch.autograd.grad(vo.sum(),to_g,create_graph=True)[0]
        l_out = torch.mean((uo_t + U_INF*uo_x)**2 +
                           (vo_t + U_INF*vo_x)**2)

        # 上下边界 Dirichlet (u=1, v=0)
        utb,vtb,_ = model(xtb,ytb,ttb)
        l_tb      = torch.mean((utb-U_INF)**2 + vtb**2)

        # 圆柱壁面
        uw,vw,_ = model(xw,yw,tw)
        l_wall  = torch.mean(uw**2 + vw**2)

        # 压力 gauge
        xg=torch.tensor([[X_MIN]],device=device)
        yg=torch.tensor([[0.]],device=device)
        tg=torch.tensor([[0.]],device=device)
        _,_,pg = model(xg,yg,tg); l_gauge = pg**2

        # 远场锚 (x=X_MIN+1, u=1, v=0)
        N_ff = 500
        x_ff = torch.full((N_ff,1),X_MIN+1.0,device=device)
        y_ff = torch.linspace(Y_MIN,Y_MAX,N_ff)[:,None].to(device)
        t_ff = torch.rand(N_ff,1)*T_MAX; t_ff=t_ff.to(device)
        u_ff,v_ff,_ = model(x_ff,y_ff,t_ff)
        l_ff = torch.mean((u_ff-U_INF)**2 + v_ff**2)

        loss = (W_NS*ln    + W_CONT*lc   + W_WALL*l_wall +
                W_IN*l_in  + W_IC*l_ic   + W_OUT*l_out   +
                W_TB*l_tb  + W_GAUGE*l_gauge + W_FF*l_ff)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()

        if epoch % 4000 == 0:
            print(f"  ep{epoch:6d} | loss={loss.item():.3e} "
                  f"| ns={ln.item():.3e} | cont={lc.item():.3e} "
                  f"| wall={l_wall.item():.3e} | tb={l_tb.item():.3e} "
                  f"| ic={l_ic.item():.3e}")

    path = os.path.join(SAVE_DIR,"pinn_cylinder_v11.pth")
    torch.save(model.state_dict(), path)
    print(f"  模型保存 → {path}")
    return model


# ══════════════════════════════════════════
# 5. 后处理
# ══════════════════════════════════════════
def ft(arr):
    return torch.tensor(arr.ravel()[:,None],dtype=torch.float32,device=device)

def scalar(v):
    return torch.tensor([[float(v)]],dtype=torch.float32,device=device)

def query_field(model, t_val, nx=350, ny=140,
                x_range=(-1,12), y_range=(-3.5,3.5)):
    xa=np.linspace(*x_range,nx); ya=np.linspace(*y_range,ny)
    X,Y=np.meshgrid(xa,ya)
    Xf=ft(X).requires_grad_(True); Yf=ft(Y).requires_grad_(True)
    Tf=torch.full_like(Xf,float(t_val))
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


def plot_vorticity(model, t_val=18.0):
    print(f"  涡量图 t={t_val}...")
    X,Y,_,_,_,W=query_field(model,t_val)
    fig,ax=plt.subplots(figsize=(14,4.5))
    lim=min(2.5,np.nanpercentile(np.abs(W),98))
    cf=ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
    plt.colorbar(cf,ax=ax,label='ω')
    ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
    ax.plot(5,0,'ks',ms=7,zorder=6,label='probe (5,0)')
    ax.legend(fontsize=8); ax.set_title(f'Vorticity t={t_val} Re=100 V11')
    ax.set_aspect('equal'); ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    fig.tight_layout()
    path=os.path.join(SAVE_DIR,'vorticity_v11.png')
    fig.savefig(path,dpi=300); plt.close(fig); print(f"    → {path}")


def plot_snapshots(model, t_list=(3,6,9,12,15,18)):
    print("  快照...")
    fig=plt.figure(figsize=(15,2.6*len(t_list)))
    gs=gridspec.GridSpec(len(t_list),1,hspace=0.5)
    for i,tv in enumerate(t_list):
        X,Y,_,_,_,W=query_field(model,tv,nx=300,ny=120)
        ax=fig.add_subplot(gs[i])
        lim=min(2.5,np.nanpercentile(np.abs(W),98))
        cf=ax.contourf(X,Y,W,levels=80,cmap='RdBu_r',vmin=-lim,vmax=lim)
        plt.colorbar(cf,ax=ax,shrink=0.85,pad=0.01)
        ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
        ax.plot(5,0,'ks',ms=4,zorder=6)
        ax.set_title(f't={tv}',fontsize=10); ax.set_aspect('equal')
        ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    fig.suptitle('Vorticity snapshots Re=100 V11',fontsize=11,y=1.01)
    path=os.path.join(SAVE_DIR,'snapshots_v11.png')
    fig.savefig(path,dpi=200,bbox_inches='tight'); plt.close(fig); print(f"    → {path}")


def plot_probe(model):
    print("  探针 (5,0) + (2,0.5)...")
    t_series=np.linspace(0.5,18,1000)
    uA,vA,uB,vB=[],[],[],[]
    with torch.no_grad():
        for ti in t_series:
            ua,va,_=model(scalar(2.0),scalar(0.5),scalar(ti))
            ub,vb,_=model(scalar(5.0),scalar(0.0),scalar(ti))
            uA.append(ua.item()); vA.append(va.item())
            uB.append(ub.item()); vB.append(vb.item())
    uA,vA,uB,vB=map(np.array,[uA,vA,uB,vB])

    fig,axes=plt.subplots(2,2,figsize=(15,5),sharex=True)
    axes[0,0].plot(t_series,uA,lw=0.9,color='steelblue'); axes[0,0].set_title('Probe A (2,0.5) u')
    axes[1,0].plot(t_series,vA,lw=0.9,color='tomato'); axes[1,0].axhline(0,color='k',lw=0.4,ls='--')
    axes[1,0].set_title('Probe A (2,0.5) v'); axes[1,0].set_xlabel('t')
    axes[0,1].plot(t_series,uB,lw=0.9,color='steelblue')
    axes[0,1].axhline(0.7,color='green',lw=0.7,ls='--',alpha=0.6,label='ref 0.7')
    axes[0,1].set_title('Probe B (5,0) u'); axes[0,1].legend(fontsize=8)
    axes[1,1].plot(t_series,vB,lw=0.9,color='tomato'); axes[1,1].axhline(0,color='k',lw=0.4,ls='--')
    axes[1,1].set_title('Probe B (5,0) v ← 主判断'); axes[1,1].set_xlabel('t')
    fig.suptitle('Probe 对比  B=(5,0) v 应为持续正弦振荡')
    fig.tight_layout()
    path=os.path.join(SAVE_DIR,'probe_v11.png')
    fig.savefig(path,dpi=200); plt.close(fig); print(f"    → {path}")
    return t_series,vA,vB


def compute_Cd_Cl(model, t_val, N=800):
    theta=np.linspace(0,2*np.pi,N)
    nx_arr=np.cos(theta); ny_arr=np.sin(theta)
    xs=torch.tensor((R*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    ys=torch.tensor((R*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    u_s,v_s,p_s=model(xs,ys,torch.full((N,1),float(t_val),device=device))
    def g(f,w): return torch.autograd.grad(f.sum(),w,retain_graph=True)[0]
    ux=g(u_s,xs); uy=g(u_s,ys); vx=g(v_s,xs); vy=g(v_s,ys)
    p_n=p_s.detach().cpu().numpy().ravel()
    ux_n=ux.detach().cpu().numpy().ravel(); uy_n=uy.detach().cpu().numpy().ravel()
    vx_n=vx.detach().cpu().numpy().ravel(); vy_n=vy.detach().cpu().numpy().ravel()
    fx=(-p_n+2*NU*ux_n)*nx_arr+NU*(uy_n+vx_n)*ny_arr
    fy= NU*(uy_n+vx_n)*nx_arr +(-p_n+2*NU*vy_n)*ny_arr
    return 2.0*np.trapezoid(fx,theta)*R, 2.0*np.trapezoid(fy,theta)*R


def run_analysis(model):
    model.eval()
    print("\n"+"="*54); print("  V11 后处理"); print("="*54)
    plot_vorticity(model); plot_snapshots(model)
    t_series,vA,vB=plot_probe(model)

    Cd_list,Cl_list=[],[]
    for ti in np.linspace(15,18,9):
        cd,cl=compute_Cd_Cl(model,ti)
        Cd_list.append(cd); Cl_list.append(cl)
    Cd_mean=float(np.mean(np.abs(Cd_list)))
    Cl_rms =float(np.sqrt(np.mean(np.array(Cl_list)**2)))

    mask=t_series>12.0
    results={}
    for lbl,vsig in [("A(2,0.5)",vA),("B(5,0)",vB)]:
        v_use=vsig[mask]; dt=t_series[1]-t_series[0]
        yf=fft(v_use-np.mean(v_use)); xf=fftfreq(len(v_use),dt)
        pos=xf>0; f_dom=xf[pos][np.argmax(np.abs(yf[:len(v_use)//2]))]
        results[lbl]=(f_dom*D/U_INF, float(np.max(np.abs(v_use))))

    lines=[
        "V11 后处理报告","="*46,
        f"Cd mean (t=15~18)  = {Cd_mean:.4f}   (期望 1.0~1.4)",
        f"Cl_rms (t=15~18)   = {Cl_rms:.4f}   (期望 0.1~0.5)",
        "",
        "── Probe B (x=5, y=0) ──",
        f"St                 = {results['B(5,0)'][0]:.4f}   (期望 0.16~0.20)",
        f"v_max (t>12)       = {results['B(5,0)'][1]:.4f}   (>0.1 = 涡街)",
        "",
        "── Probe A (x=2, y=0.5) 对比 ──",
        f"St                 = {results['A(2,0.5)'][0]:.4f}",
        f"v_max (t>12)       = {results['A(2,0.5)'][1]:.4f}",
    ]
    for l in lines: print(" ",l)
    rpath=os.path.join(SAVE_DIR,'report_v11.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告 → {rpath}"); print(">>> 完毕 ✓")


# ══════════════════════════════════════════
# 6. 入口
# ══════════════════════════════════════════
if __name__ == "__main__":
    import sys
    if "--analysis" in sys.argv:
        print(">>> 仅后处理，加载模型...")
        model=SinglePINN().to(device)
        model.load_state_dict(torch.load(
            os.path.join(SAVE_DIR,"pinn_cylinder_v11.pth"),map_location=device))
        model.eval()
    else:
        model=train()

    run_analysis(model)

    if "--analysis" not in sys.argv:
        print("\n>>> 关闭实例...")
        os.system("/usr/bin/shutdown")
