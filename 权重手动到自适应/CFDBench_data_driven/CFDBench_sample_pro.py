"""
CFDBench 圆柱绕流 Data-Driven PINN
✅ 修复版+配点加密增强：保留原有逻辑 + 网格法配点采样 + 可配置配点数量
学长要求的标准物理版本（完全兼容原有逻辑）
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import glob
from scipy.fft import fft, fftfreq

# ── 全局设置（新增配点加密参数，核心兼容原有逻辑）────────────────────────────
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_DIR = "/root/CFDBench/result"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f">>> CFDBench Data-Driven PINN | Fixed Version + 配点加密 | device: {device}")

# 物理参数（完全匹配CFDBench圆柱绕流，无修改）
RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
X_MIN, X_MAX = -5.0, 15.0
Y_MIN, Y_MAX = -6.0,  6.0
T_MAX        = 0.22    # 匹配case0数据时间范围

# 损失权重（优化后，无修改）
W_DATA  = 1.0
W_NS    = 1.0
W_CONT  = 1.0
W_WALL  = 10.0
W_IN    = 10.0
W_TB    = 10.0
W_GAUGE = 10.0
W_OUT   = 5.0

# ── 配点加密核心参数（新增！可自由调整加密程度）────────────────────────────
# 数据配点（替代原有硬编码的5000）
DATA_POINTS = 20000  # 加密：原5000 → 20000（可继续调大）
DATA_SAMPLE_MODE = "grid"  # "grid"网格法（按空间/时间分块） | "random"原有随机采样
WALL_DATA_POINTS = 2000   # 壁面数据配点（原1000 → 2000）

# PDE配点（替代原有硬编码的15000）
PDE_POINTS = 60000  # 加密：原15000 → 60000（可继续调大）
PDE_RING_RATIO = 0.35  # 圆柱周边配点比例（原0.3 → 0.35，加密核心区）
PDE_WAKE_RATIO = 0.25  # 尾流区配点比例（原0.2 → 0.25，加密尾流）

# 边界配点（替代原有硬编码的3000）
BC_POINTS = 12000  # 加密：原3000 → 12000（可继续调大）

# ── 网络架构（无任何修改）────────────────────────────────────────────────────────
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

# ── 数据加载（新增网格法配点采样，保留原有随机采样）────────────────────────────
def load_data():
    DATA_ROOT = "/root/CFDBench/data/cylinder/bc/case000/"
    txt_files = sorted(glob.glob(os.path.join(DATA_ROOT, "data0-*.txt")))
    print(f"  加载CFDBench数据: {len(txt_files)}个时间步")
    
    X_all, Y_all, T_all, U_all, V_all, P_all = [], [], [], [], [], []
    for i, txt_path in enumerate(txt_files):
        t_val = i * 0.01
        data = np.loadtxt(txt_path, skiprows=1)
        
        # 列索引（7列数据，无修改）
        x = data[:, 1]
        y = data[:, 2]
        u = data[:, 5]
        v = data[:, 4]
        p = data[:, 6]
        t = np.full_like(x, t_val)
        
        X_all.append(x)
        Y_all.append(y)
        T_all.append(t)
        U_all.append(u)
        V_all.append(v)
        P_all.append(p)
    
    X = np.concatenate(X_all)
    Y = np.concatenate(Y_all)
    T = np.concatenate(T_all)
    U = np.concatenate(U_all)
    V = np.concatenate(V_all)
    P = np.concatenate(P_all)
    
    global T_MAX
    T_MAX = T.max()
    
    # 打印数据实际范围（无修改）
    print(f"  数据坐标范围: x=[{X.min():.2f}, {X.max():.2f}] | y=[{Y.min():.2f}, {Y.max():.2f}]")
    print(f"  总数据点: {X.shape[0]} | 时间范围: [{T.min():.2f}, {T.max():.2f}]s")

    # ── 配点采样核心修改：网格法 + 随机法可选 ───────────────────
    total = X.shape[0]
    if DATA_SAMPLE_MODE == "grid":
        print(f"  网格法采样: {DATA_POINTS}个点（按时间+空间分块均匀采样）")
        unique_t = np.unique(T)
        points_per_t = DATA_POINTS // len(unique_t)
        idx_list = []

        for t_val in unique_t:
            t_mask = T == t_val
            x_t = X[t_mask]
            y_t = Y[t_mask]
            idx_t = np.where(t_mask)[0]

            if len(idx_t) <= points_per_t:
                idx_list.append(idx_t)
                continue

            # ✅ 修复：简化网格采样逻辑
            # 分层采样：壁面区(r<1.5) 60% + 远场 40%
            r_t = np.sqrt(x_t**2 + y_t**2)
            wall_mask = r_t < 1.5
            n_wall = int(points_per_t * 0.6)
            n_far = points_per_t - n_wall

            wall_idx = idx_t[wall_mask]
            far_idx = idx_t[~wall_mask]

            if len(wall_idx) >= n_wall:
                sampled_wall = np.random.choice(wall_idx, n_wall, replace=False)
            else:
                sampled_wall = wall_idx

            if len(far_idx) >= n_far:
                sampled_far = np.random.choice(far_idx, n_far, replace=False)
            else:
                sampled_far = far_idx

            idx_list.append(np.concatenate([sampled_wall, sampled_far]))

        idx = np.concatenate(idx_list)
        if len(idx) > DATA_POINTS:
            idx = np.random.choice(idx, DATA_POINTS, replace=False)
    else:
        print(f"  随机采样: {DATA_POINTS}个点（原有逻辑）")
        idx = np.random.choice(total, DATA_POINTS, replace=False)

    print(f"  采样完成: 实际采样数={len(idx)} | 目标={DATA_POINTS}")

    def to_t(arr): 
        return torch.tensor(arr[idx, None], dtype=torch.float32, device=device)
    return to_t(X), to_t(Y), to_t(T), to_t(U), to_t(V), to_t(P), np.unique(T)

# ── PDE损失（无任何修改）────────────────────────────────────────────────────────
def pde_loss(model, x, y, t):
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    t = t.requires_grad_(True)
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

# ── 配置点采样（PDE配点加密，保留原有逻辑）────────────────────────────────────
def sample_pde():
    N = PDE_POINTS  # 使用加密后的总点数
    N_ring = int(PDE_RING_RATIO * N)  # 圆柱周边配点（加密比例）
    theta_r = torch.rand(N_ring, 1) * 2 * np.pi
    r_ring  = torch.rand(N_ring, 1) * 0.48 + R + 0.02
    x_ring  = r_ring * torch.cos(theta_r)
    y_ring  = r_ring * torch.sin(theta_r)
    t_ring  = torch.rand(N_ring, 1) * T_MAX

    N_wake = int(PDE_WAKE_RATIO * N)  # 尾流区配点（加密比例）
    x_wake = torch.rand(N_wake, 1) * 8.0
    y_wake = torch.rand(N_wake, 1) * 4.0 - 2.0
    t_wake = torch.rand(N_wake, 1) * T_MAX
    m_wake = (x_wake**2 + y_wake**2) > (R + 0.02)**2
    x_wake = x_wake[m_wake].view(-1,1)
    y_wake = y_wake[m_wake].view(-1,1)
    t_wake = t_wake[m_wake].view(-1,1)

    N_far  = N - N_ring - len(x_wake)  # 远场配点（剩余数量）
    x_far  = torch.rand(N_far, 1) * (X_MAX - X_MIN) + X_MIN
    y_far  = torch.rand(N_far, 1) * (Y_MAX - Y_MIN) + Y_MIN
    t_far  = torch.rand(N_far, 1) * T_MAX
    m_far  = (x_far**2 + y_far**2) > (R + 0.02)**2
    x_far  = x_far[m_far].view(-1,1)
    y_far  = y_far[m_far].view(-1,1)
    t_far  = t_far[m_far].view(-1,1)

    xp = torch.cat([x_ring, x_wake, x_far])
    yp = torch.cat([y_ring, y_wake, y_far])
    tp = torch.cat([t_ring, t_wake, t_far])
    return xp.to(device), yp.to(device), tp.to(device)

# ── 边界配点采样（加密，保留原有逻辑）────────────────────────────────────
def sample_bc():
    N = BC_POINTS  # 使用加密后的边界配点数
    tr = lambda: torch.rand(N, 1) * T_MAX
    xi  = torch.full((N,1), X_MIN); yi = torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; ti = tr()
    xo  = torch.full((N,1), X_MAX); yo = torch.rand(N,1)*(Y_MAX-Y_MIN)+Y_MIN; to = tr()
    xtb = torch.rand(N,1)*(X_MAX-X_MIN)+X_MIN
    ytb = torch.cat([torch.full((N//2,1), Y_MAX), torch.full((N//2,1), Y_MIN)]); ttb = tr()
    th  = torch.linspace(0, 2*np.pi, N)[:,None]  # 壁面配点加密（N增大）
    xw  = R*torch.cos(th); yw = R*torch.sin(th); tw = tr()
    
    xi,yi,ti = xi.to(device), yi.to(device), ti.to(device)
    xo,yo,to = xo.to(device), yo.to(device), to.to(device)
    xtb,ytb,ttb = xtb.to(device), ytb.to(device), ttb.to(device)
    xw,yw,tw = xw.to(device), yw.to(device), tw.to(device)
    
    return (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw)

# ── 训练循环（仅修改配点相关参数调用，核心逻辑无修改）──────────────────────
def train():
    # 加载数据（使用新的配点参数）
    x_d, y_d, t_d, u_d, v_d, p_d, t_star = load_data()
    model = CylinderPINN().to(device)
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=8000, gamma=0.5)
    EPOCHS = 30000

    for epoch in range(EPOCHS):
        opt.zero_grad()

        # 数据损失 + ✅ 壁面区域加权
        u_p, v_p, p_p = model(x_d, y_d, t_d)
        r_d = torch.sqrt(x_d**2 + y_d**2)
        wall_mask = r_d < 1.5  # 壁面1.5D范围内

        # 全局数据损失
        l_data = (torch.mean((u_p - u_d)**2) +
                  torch.mean((v_p - v_d)**2) +
                  torch.mean((p_p - p_d)**2))

        # 壁面区域额外损失（5倍权重）
        if wall_mask.sum() > 0:
            l_wall_data = (torch.mean((u_p[wall_mask] - u_d[wall_mask])**2) +
                          torch.mean((v_p[wall_mask] - v_d[wall_mask])**2) +
                          torch.mean((p_p[wall_mask] - p_d[wall_mask])**2))
            l_data = l_data + 5.0 * l_wall_data

        # PDE损失（使用加密后的PDE配点）
        xp, yp, tp = sample_pde()
        lc, ln     = pde_loss(model, xp, yp, tp)

        # 边界条件（使用加密后的边界配点）
        (xi,yi,ti), (xo,yo,to), (xtb,ytb,ttb), (xw,yw,tw) = sample_bc()

        # 入口：来流速度（无修改）
        ui, vi, _ = model(xi, yi, ti)
        l_in      = torch.mean((ui - U_INF)**2 + vi**2)
        
        # 正确出口：对流边界（零梯度，无修改）
        xo.requires_grad_(True)
        uo, vo, _ = model(xo, yo, to)
        u_x = torch.autograd.grad(uo.sum(), xo, create_graph=True)[0]
        v_x = torch.autograd.grad(vo.sum(), xo, create_graph=True)[0]
        l_out = torch.mean(u_x**2 + v_x**2)
        
        # 上下边界（无修改）
        utb, vtb, _ = model(xtb, ytb, ttb)
        l_tb        = torch.mean((utb - U_INF)**2 + vtb**2)
        
        # 壁面无滑移（无修改）
        uw, vw, _ = model(xw, yw, tw)
        l_wall    = torch.mean(uw**2 + vw**2)
        
        # 正确压力基准（无修改）
        x_gauge = torch.tensor([[X_MAX]], device=device)
        y_gauge = torch.tensor([[Y_MIN]], device=device)
        t_gauge = torch.tensor([[0.0]], device=device)
        _, _, p_gauge = model(x_gauge, y_gauge, t_gauge)
        l_gauge = (p_gauge - 0.0) ** 2

        # 总损失（无修改）
        loss = (W_DATA*l_data + W_NS*ln + W_CONT*lc +
                W_WALL*l_wall + W_IN*l_in + W_TB*l_tb +
                W_OUT*l_out + W_GAUGE*l_gauge)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()

        if epoch % 3000 == 0:
            print(f"  ep{epoch:6d} | total={loss.item():.3e} "
                  f"| data={l_data.item():.3e} | ns={ln.item():.3e}")

    path = os.path.join(SAVE_DIR, "cfdbench_cylinder.pth")
    torch.save(model.state_dict(), path)
    print(f"  模型保存 → {path}")
    return model, t_star

# ── 后处理（无任何修改）──────────────────────────────────────────────────────────
def ft(arr):
    return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)
def sc(v):
    return torch.tensor([[float(v)]], dtype=torch.float32, device=device)

def query_field(model, t_val, nx=400, ny=160, xr=(-1,12), yr=(-4,4)):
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
    print("\n"+"="*54); print("  CFDBench 结果分析"); print("="*54)

    # 涡量图
    print("  生成涡量图...")
    X,Y,_,_,_,W=query_field(model, t_val=T_MAX)
    fig,ax=plt.subplots(figsize=(14,5))
    lim=min(2.5,np.nanpercentile(np.abs(W),98))
    cf=ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
    plt.colorbar(cf,ax=ax,label='Vorticity ω')
    ax.add_patch(plt.Circle((0,0),R,color='k',zorder=5))
    ax.set_title(f'Vorticity t={T_MAX}s Re=100 (CFDBench Data-Driven PINN)')
    ax.set_aspect('equal'); ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR,'vorticity.png'),dpi=300); plt.close(fig)

    # 探针+FFT
    print("  生成探针曲线+FFT...")
    t_series=np.linspace(0.05, T_MAX, 500)
    uA,vA,uB,vB=[],[],[],[]
    with torch.no_grad():
        for ti in t_series:
            ua,va,_=model(sc(2.0),sc(0.5),sc(ti))
            ub,vb,_=model(sc(5.0),sc(0.0),sc(ti))
            uA.append(ua.item()); vA.append(va.item())
            uB.append(ub.item()); vB.append(vb.item())
    uA,vA,uB,vB=map(np.array,[uA,vA,uB,vB])

    # 探针图
    fig,axes=plt.subplots(2,2,figsize=(15,5),sharex=True)
    axes[0,0].plot(t_series,uA,lw=0.9,color='steelblue'); axes[0,0].set_title('Probe A (2,0.5) u')
    axes[1,0].plot(t_series,vA,lw=0.9,color='tomato'); axes[1,0].axhline(0,color='k',lw=0.4,ls='--')
    axes[1,0].set_title('Probe A (2,0.5) v'); axes[1,0].set_xlabel('t (s)')
    axes[0,1].plot(t_series,uB,lw=0.9,color='steelblue'); axes[0,1].set_title('Probe B (5,0) u')
    axes[1,1].plot(t_series,vB,lw=0.9,color='tomato'); axes[1,1].axhline(0,color='k',lw=0.4,ls='--')
    axes[1,1].set_title('Probe B (5,0) v'); axes[1,1].set_xlabel('t (s)')
    fig.suptitle('Probe Signals')
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR,'probe.png'),dpi=200); plt.close(fig)

    # FFT
    mask=t_series>0.1; v_use=vB[mask]; dt=t_series[1]-t_series[0]; N=len(v_use)
    yf=fft(v_use-np.mean(v_use)); xf=fftfreq(N,dt); pos=xf>0
    xf_p=xf[pos]; yf_p=np.abs(yf[pos]); f_dom=xf_p[np.argmax(yf_p)]; St=f_dom*D/U_INF

    fig2,ax2=plt.subplots(figsize=(9,4))
    ax2.plot(xf_p,yf_p,lw=1.0,color='steelblue')
    ax2.axvline(f_dom,color='tomato',lw=1.5,ls='--',label=f'Peak f={f_dom:.4f} Hz  St={St:.4f}')
    ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('Amplitude')
    ax2.set_title('FFT spectrum  Probe B v(t)')
    ax2.set_xlim(0,5.0); ax2.legend()
    fig2.tight_layout()
    fig2.savefig(os.path.join(SAVE_DIR,'fft.png'),dpi=200); plt.close(fig2)

    # Cd/Cl计算 ✅ 优化：增加时间点和积分点数
    print("  计算Cd/Cl...")
    Cd_list,Cl_list=[],[]
    n_theta = 2000  # 积分点数：800 → 2000
    n_times = 20    # 时间点数：5 → 20
    for ti in np.linspace(0.1, T_MAX, n_times):
        theta=np.linspace(0,2*np.pi,n_theta); nx_arr=np.cos(theta); ny_arr=np.sin(theta)
        xs=torch.tensor((R*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
        ys=torch.tensor((R*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
        u_s,v_s,p_s=model(xs,ys,torch.full((n_theta,1),float(ti),device=device))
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

    # 生成报告
    lines=[
        "CFDBench Data-Driven PINN -- 修复版+配点加密结果报告",
        "="*46,
        f"Cd mean  = {Cd_mean:.4f}",
        f"Cl_rms   = {Cl_rms:.4f}",
        f"St       = {St:.4f}",
        f"v_max    = {vmax:.4f}",
        f"配点配置: 数据点={DATA_POINTS} | PDE点={PDE_POINTS} | 边界点={BC_POINTS}",
    ]
    for l in lines: print(" ",l)
    rpath=os.path.join(SAVE_DIR,'report.txt')
    with open(rpath,'w') as f: f.write("\n".join(lines)+"\n")
    print(f"\n  报告保存 → {rpath}"); print(">>> 分析完成 ✓")

# ── 入口（无修改）────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if "--analysis" in sys.argv:
        print(">>> 仅后处理模式...")
        model = CylinderPINN().to(device)
        model.load_state_dict(torch.load(
            os.path.join(SAVE_DIR, "cfdbench_cylinder.pth"), map_location=device))
        model.eval()
        t_star = np.linspace(0, T_MAX, 51)
    else:
        model, t_star = train()

    run_analysis(model, t_star)