"""
ReLoBRaLo v2 pth本地分析脚本（CPU，不需要GPU和数据文件）
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.fft import fft, fftfreq

# ── 配置 ─────────────────────────────────────────────────────────────────────
PTH_PATH = r"c:\Users\lenovo\Downloads\PINN\adaptive_weight_ReLoBRaLo_v2\cfdbench_adaptive_ReLoBRaLo_v2.pth"
SAVE_DIR = r"c:\Users\lenovo\Downloads\PINN\adaptive_weight_ReLoBRaLo_v2\analysis_local"
os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device('cpu')

# 物理常数（和训练时保持完全一致的无量纲体系）
RE, NU, U_INF, D, R = 100.0, 1/100.0, 1.0, 1.0, 0.5
R_ACTUAL = 0.01    # 仅用于涡量图mask（真实坐标系）
# 域范围（和训练时一致）
X_MIN, X_MAX = -0.06, 0.16
Y_MIN, Y_MAX = -0.06, 0.06
T_MAX        = 6.19

# ── 网络定义（必须和训练完全一致）────────────────────────────────────────────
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
model.set_domain(X_MIN, X_MAX, Y_MIN, Y_MAX, T_MAX)
model.eval()
print(f"  模型加载成功 | 参数量: {sum(p.numel() for p in model.parameters()):,}")
print(f"  域范围: x=[{X_MIN},{X_MAX}] y=[{Y_MIN},{Y_MAX}] T={T_MAX}")

# ── 工具函数 ─────────────────────────────────────────────────────────────────
def ft(arr): return torch.tensor(arr.ravel()[:,None], dtype=torch.float32, device=device)
def sc(v):   return torch.tensor([[float(v)]], dtype=torch.float32, device=device)

def query_field(t_val, nx=300, ny=120):
    xa=np.linspace(X_MIN,X_MAX,nx); ya=np.linspace(Y_MIN,Y_MAX,ny)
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
    mask=(X**2+Y**2)<(R_ACTUAL**2)
    for arr in (U,V,P,W): arr[mask]=np.nan
    return X,Y,U,V,P,W

# ── 1. 涡量图 ────────────────────────────────────────────────────────────────
print("\n  生成涡量图...")
X,Y,_,_,_,W=query_field(T_MAX)
print(f"  涡量范围: [{np.nanmin(W):.4e}, {np.nanmax(W):.4e}]")
lim=np.nanpercentile(np.abs(W),98)
print(f"  98百分位 lim={lim:.4e}")
fig,ax=plt.subplots(figsize=(12,4))
cf=ax.contourf(X,Y,W,levels=100,cmap='RdBu_r',vmin=-lim,vmax=lim)
plt.colorbar(cf,ax=ax,label='Vorticity ω')
ax.set_title(f'Vorticity t={T_MAX}s Re={RE:.0f} (ReLoBRaLo v2)')
ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
fig.tight_layout()
fig.savefig(os.path.join(SAVE_DIR,'vorticity.png'),dpi=200); plt.close(fig)
print(f"  → {SAVE_DIR}/vorticity.png")

# ── 2. 探针信号 ──────────────────────────────────────────────────────────────
print("  生成探针信号...")
t_series=np.linspace(0.05, T_MAX, 500)
uA,vA,uB,vB=[],[],[],[]
with torch.no_grad():
    for ti in t_series:
        ua,va,_=model(sc(0.006),sc(0.006),sc(ti))
        ub,vb,_=model(sc(0.072),sc(0.0),sc(ti))
        uA.append(ua.item()); vA.append(va.item())
        uB.append(ub.item()); vB.append(vb.item())
uA,vA,uB,vB=map(np.array,[uA,vA,uB,vB])
fig,axes=plt.subplots(2,2,figsize=(14,5),sharex=True)
axes[0,0].plot(t_series,uA,lw=0.9); axes[0,0].set_title('Probe A (0.006,0.006) u')
axes[1,0].plot(t_series,vA,lw=0.9,color='tomato'); axes[1,0].axhline(0,color='k',lw=0.4,ls='--')
axes[1,0].set_title('Probe A v'); axes[1,0].set_xlabel('t (s)')
axes[0,1].plot(t_series,uB,lw=0.9); axes[0,1].set_title('Probe B (0.072,0) u')
axes[1,1].plot(t_series,vB,lw=0.9,color='tomato'); axes[1,1].axhline(0,color='k',lw=0.4,ls='--')
axes[1,1].set_title('Probe B v'); axes[1,1].set_xlabel('t (s)')
fig.suptitle('Probe Signals (ReLoBRaLo v2 - Local)')
fig.tight_layout()
fig.savefig(os.path.join(SAVE_DIR,'probe.png'),dpi=200); plt.close(fig)
print(f"  → {SAVE_DIR}/probe.png")

# ── 3. FFT ───────────────────────────────────────────────────────────────────
mask=t_series>0.5; v_use=vB[mask]; dt=t_series[1]-t_series[0]; N=len(v_use)
yf=fft(v_use-np.mean(v_use)); xf=fftfreq(N,dt); pos=xf>0
xf_p=xf[pos]; yf_p=np.abs(yf[pos]); f_dom=xf_p[np.argmax(yf_p)]; St=f_dom*D/U_INF
print(f"  St={St:.4f}  f_dom={f_dom:.4f} Hz  v_max={np.max(np.abs(v_use)):.4f}")
fig2,ax2=plt.subplots(figsize=(9,4))
ax2.plot(xf_p,yf_p,lw=1.0)
ax2.axvline(f_dom,color='tomato',lw=1.5,ls='--',label=f'Peak f={f_dom:.4f} St={St:.4f}')
ax2.axvline(0.17,color='gray',lw=1.0,ls=':',label='Ref St=0.17')
ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('Amplitude')
ax2.set_title('FFT spectrum Probe B v(t) (ReLoBRaLo v2)')
ax2.set_xlim(0,5.0); ax2.legend()
fig2.tight_layout()
fig2.savefig(os.path.join(SAVE_DIR,'fft.png'),dpi=200); plt.close(fig2)
print(f"  → {SAVE_DIR}/fft.png")

# ── 4. Cd/Cl（用R_ACTUAL积分）───────────────────────────────────────────────
print("  计算 Cd/Cl...")
Cd_list,Cl_list=[],[]
for ti in np.linspace(0.5*T_MAX, T_MAX, 8):
    theta=np.linspace(0,2*np.pi,800); nx_arr=np.cos(theta); ny_arr=np.sin(theta)
    xs=torch.tensor((R_ACTUAL*nx_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    ys=torch.tensor((R_ACTUAL*ny_arr)[:,None],dtype=torch.float32,device=device).requires_grad_(True)
    u_s,v_s,p_s=model(xs,ys,torch.full((800,1),float(ti),device=device))
    def g(f,w): return torch.autograd.grad(f.sum(),w,retain_graph=True)[0]
    ux=g(u_s,xs); uy=g(u_s,ys); vx=g(v_s,xs); vy=g(v_s,ys)
    p_n=p_s.detach().cpu().numpy().ravel()
    ux_n=ux.detach().cpu().numpy().ravel(); uy_n=uy.detach().cpu().numpy().ravel()
    vx_n=vx.detach().cpu().numpy().ravel(); vy_n=vy.detach().cpu().numpy().ravel()
    fx=(-p_n+2*NU*ux_n)*nx_arr+NU*(uy_n+vx_n)*ny_arr
    fy= NU*(uy_n+vx_n)*nx_arr+(-p_n+2*NU*vy_n)*ny_arr
    cd=2.0*np.trapezoid(fx,theta)*R
    cl=2.0*np.trapezoid(fy,theta)*R
    Cd_list.append(cd); Cl_list.append(cl)
    print(f"    t={ti:.2f}s  Cd={cd:.4f}  Cl={cl:.4f}")

Cd_mean=float(np.mean(np.abs(Cd_list)))
Cl_rms=float(np.sqrt(np.mean(np.array(Cl_list)**2)))
vmax=float(np.max(np.abs(v_use)))

# ── 5. 报告 ──────────────────────────────────────────────────────────────────
lines=[
    "CFDBench Data-Driven PINN -- ReLoBRaLo v2本地分析报告",
    "="*50,
    f"Cd mean  = {Cd_mean:.4f}   (ref ~1.33)",
    f"Cl_rms   = {Cl_rms:.4f}   (ref ~0.5)",
    f"St       = {St:.4f}   (ref ~0.164)",
    f"v_max    = {vmax:.4f}",
    f"积分半径  = {R_ACTUAL} (CFDBench实际坐标系)",
]
print("\n"+"="*50)
for l in lines: print(l)
rpath=os.path.join(SAVE_DIR,'report.txt')
with open(rpath,'w',encoding='utf-8') as f: f.write("\n".join(lines)+"\n")
print(f"\n  报告 → {rpath}")
print(">>> 本地分析完成 ✓")