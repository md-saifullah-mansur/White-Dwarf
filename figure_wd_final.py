"""
White Dwarf Mass-Radius Relation: GR (TOV) vs Newtonian
Produces TWO figures:
  1) figure_wd_theory.png — Pure theoretical (no observations)
  2) figure_wd_RE.png     — With RE J0317-853 overlaid
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 12, 'axes.labelsize': 14,
    'legend.fontsize': 11, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
})

G=6.67430e-8; c=2.99792458e10; h=6.62607015e-27
m_e=9.1093837e-28; m_H=1.6726219e-24; M_sun=1.989e33; pi=np.pi; mu_e=2.0
A_press=(pi*m_e**4*c**5)/(3*h**3)

def chandrasekhar_f(x):
    return x*(2*x**2-3)*np.sqrt(1+x**2)+3*np.arcsinh(x)
def pressure_from_x(x): return A_press*chandrasekhar_f(x)
def mass_density_from_x(x): return (8*pi/3)*(m_e*c/h)**3*mu_e*m_H*x**3
def x_from_density(rho):
    coeff=(8*pi/3)*(m_e*c/h)**3*mu_e*m_H; return (rho/coeff)**(1.0/3.0)
def pressure_from_density(rho): return pressure_from_x(x_from_density(rho))
def density_from_pressure(P):
    if P<=0: return 0.0
    x_lo,x_hi=1e-10,1e4
    for _ in range(200):
        x_mid=0.5*(x_lo+x_hi); P_mid=pressure_from_x(x_mid)
        if P_mid<P: x_lo=x_mid
        else: x_hi=x_mid
        if (x_hi-x_lo)/x_mid<1e-12: break
    return mass_density_from_x(0.5*(x_lo+x_hi))

def newtonian_rhs(r,y):
    P,m=y
    if P<=0: return [0.0,0.0]
    rho=density_from_pressure(P)
    if rho<=0: return [0.0,0.0]
    return [-G*m*rho/r**2, 4*pi*r**2*rho]

def tov_rhs(r,y):
    P,m=y
    if P<=0: return [0.0,0.0]
    rho=density_from_pressure(P)
    if rho<=0: return [0.0,0.0]
    rho_eff=rho+P/c**2; m_eff=m+4*pi*r**3*P/c**2
    metric=1.0-2*G*m/(r*c**2)
    if metric<=0: return [0.0,0.0]
    return [-G*rho_eff*m_eff/(r**2*metric), 4*pi*r**2*rho]

def solve_star(rho_c,use_tov=True):
    P_c=pressure_from_density(rho_c); r_s=1e2
    m_s=(4.0/3.0)*pi*r_s**3*rho_c; y0=[P_c,m_s]
    rhs=tov_rhs if use_tov else newtonian_rhs
    def ev(r,y): return y[0]-P_c*1e-10
    ev.terminal=True; ev.direction=-1
    sol=solve_ivp(rhs,[r_s,5e9],y0,method='RK45',events=ev,max_step=1e6,rtol=1e-10,atol=1e-10)
    if sol.t_events[0].size>0: R=sol.t_events[0][0]; M=sol.y_events[0][0][1]
    else: R=sol.t[-1]; M=sol.y[1,-1]
    return M/M_sun, R/1e5

print("Computing 120 models each...")
rho_c_array=np.logspace(4.5,11.2,120)
M_newton,R_newton,M_tov,R_tov=[],[],[],[]
for i,rho_c in enumerate(rho_c_array):
    if (i+1)%30==0: print(f"  {i+1}/120")
    try: mn,rn=solve_star(rho_c,False); M_newton.append(mn); R_newton.append(rn)
    except: M_newton.append(np.nan); R_newton.append(np.nan)
    try: mt,rt=solve_star(rho_c,True); M_tov.append(mt); R_tov.append(rt)
    except: M_tov.append(np.nan); R_tov.append(np.nan)

M_newton=np.array(M_newton); R_newton=np.array(R_newton)
M_tov=np.array(M_tov); R_tov=np.array(R_tov)
valid_n=np.isfinite(M_newton)&(R_newton>0)&(M_newton>0)
valid_t=np.isfinite(M_tov)&(R_tov>0)&(M_tov>0)

M_max_n=np.nanmax(M_newton[valid_n]); idx_n=np.nanargmax(M_newton[valid_n]); R_max_n=R_newton[valid_n][idx_n]
M_max_t=np.nanmax(M_tov[valid_t]); idx_t=np.nanargmax(M_tov[valid_t]); R_max_t=R_tov[valid_t][idx_t]
print(f"Newt: M_max={M_max_n:.4f} at R={R_max_n:.0f} km")
print(f"GR:   M_max={M_max_t:.4f} at R={R_max_t:.0f} km")
print(f"Diff: {(M_max_n-M_max_t)/M_max_n*100:.2f}%")

mask_n=valid_n&(R_newton<5000)&(R_newton>50)
mask_t=valid_t&(R_tov<5000)&(R_tov>50)

# RE J0317-853
RE_M=1.35; RE_M_err=0.03; RE_R=2435; RE_R_err=150
def find_R_at_M(Mt,Ma,Ra,vm):
    Mv=Ma[vm]; Rv=Ra[vm]; rs=[]
    for i in range(len(Mv)-1):
        if (Mv[i]-Mt)*(Mv[i+1]-Mt)<=0:
            f=(Mt-Mv[i])/(Mv[i+1]-Mv[i]); rs.append(Rv[i]+f*(Rv[i+1]-Rv[i]))
    return rs
rn135=find_R_at_M(RE_M,M_newton,R_newton,valid_n)
rt135=find_R_at_M(RE_M,M_tov,R_tov,valid_t)
Rn_pred=max(rn135) if rn135 else None
Rt_pred=max(rt135) if rt135 else None
if Rn_pred and Rt_pred:
    print(f"At M=1.35: Newt R={Rn_pred:.0f}, GR R={Rt_pred:.0f}, dR={Rn_pred-Rt_pred:.0f} km")

# ========== FIGURE 1: Theory only ==========
fig,ax=plt.subplots(figsize=(7,5))
ax.plot(R_newton[mask_n],M_newton[mask_n],color='#0055AA',ls='--',lw=2.2,label='Newtonian (Chandrasekhar)')
ax.plot(R_tov[mask_t],M_tov[mask_t],color='#CC0000',ls='-',lw=2.2,label='General Relativity (TOV)')
ax.plot(R_max_n,M_max_n,'^',color='#0055AA',ms=10,mec='black',mew=0.8,zorder=5)
ax.plot(R_max_t,M_max_t,'v',color='#CC0000',ms=10,mec='black',mew=0.8,zorder=5)
ax.annotate(f'$M_{{\\rm max}}^{{\\rm Newt}}$ = {M_max_n:.3f} $M_\\odot$',xy=(R_max_n,M_max_n),
    xytext=(R_max_n+1200,M_max_n+0.015),fontsize=10.5,color='#0055AA',fontweight='bold',
    arrowprops=dict(arrowstyle='->',color='#0055AA',lw=1.3,connectionstyle='arc3,rad=-0.15'),
    bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#0055AA',alpha=0.95,lw=0.8))
ax.annotate(f'$M_{{\\rm max}}^{{\\rm GR}}$ = {M_max_t:.3f} $M_\\odot$',xy=(R_max_t,M_max_t),
    xytext=(R_max_t+1500,M_max_t-0.045),fontsize=10.5,color='#CC0000',fontweight='bold',
    arrowprops=dict(arrowstyle='->',color='#CC0000',lw=1.3,connectionstyle='arc3,rad=0.15'),
    bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#CC0000',alpha=0.95,lw=0.8))
mid_R=min(R_max_n,R_max_t)-250
ax.annotate('',xy=(mid_R,M_max_t),xytext=(mid_R,M_max_n),arrowprops=dict(arrowstyle='<->',color='#660099',lw=1.8))
ax.text(mid_R-180,(M_max_n+M_max_t)/2,f'$\\Delta M$ = {(M_max_n-M_max_t):.3f} $M_\\odot$\n({(M_max_n-M_max_t)/M_max_n*100:.1f}%)',
    fontsize=9,color='#660099',ha='right',va='center',fontweight='bold',
    bbox=dict(boxstyle='round,pad=0.2',fc='#F3E8FF',ec='#660099',alpha=0.9,lw=0.6))
ax.axhline(y=M_max_n,color='#0055AA',ls=':',alpha=0.25,lw=0.8)
ax.axhline(y=M_max_t,color='#CC0000',ls=':',alpha=0.25,lw=0.8)
ax.set_xlabel('Radius $R$ [km]'); ax.set_ylabel('Mass $M$ [$M_\\odot$]')
ax.set_xlim(0,5000); ax.set_ylim(1.15,1.50)
ax.legend(loc='lower left',framealpha=0.95,edgecolor='gray',fontsize=10.5)
ax.grid(True,alpha=0.2,ls='-',lw=0.5)
ax.text(0.97,0.04,'Chandrasekhar EOS, $\\mu_e = 2$',transform=ax.transAxes,fontsize=8.5,ha='right',va='bottom',color='gray',style='italic')
plt.tight_layout()
plt.savefig('figure_wd_theory.png',dpi=300,bbox_inches='tight',facecolor='white',edgecolor='none')
plt.savefig('figure_wd_theory.pdf',dpi=300,bbox_inches='tight',facecolor='white',edgecolor='none')
plt.close()
print("Saved: figure_wd_theory.png/pdf")

# ========== FIGURE 2: With RE J0317-853 ==========
fig,ax=plt.subplots(figsize=(8,5.5))
ax.plot(R_newton[mask_n],M_newton[mask_n],color='#0055AA',ls='--',lw=2.2,label='Newtonian (Chandrasekhar)')
ax.plot(R_tov[mask_t],M_tov[mask_t],color='#CC0000',ls='-',lw=2.2,label='General Relativity (TOV)')
ax.plot(R_max_n,M_max_n,'^',color='#0055AA',ms=10,mec='black',mew=0.8,zorder=5)
ax.plot(R_max_t,M_max_t,'v',color='#CC0000',ms=10,mec='black',mew=0.8,zorder=5)
ax.annotate(f'$M_{{\\rm max}}^{{\\rm Newt}}$ = {M_max_n:.3f} $M_\\odot$',xy=(R_max_n,M_max_n),
    xytext=(R_max_n+1200,M_max_n+0.015),fontsize=10,color='#0055AA',fontweight='bold',
    arrowprops=dict(arrowstyle='->',color='#0055AA',lw=1.3,connectionstyle='arc3,rad=-0.15'),
    bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#0055AA',alpha=0.95,lw=0.8))
ax.annotate(f'$M_{{\\rm max}}^{{\\rm GR}}$ = {M_max_t:.3f} $M_\\odot$',xy=(R_max_t,M_max_t),
    xytext=(R_max_t+1500,M_max_t-0.045),fontsize=10,color='#CC0000',fontweight='bold',
    arrowprops=dict(arrowstyle='->',color='#CC0000',lw=1.3,connectionstyle='arc3,rad=0.15'),
    bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#CC0000',alpha=0.95,lw=0.8))
mid_R=min(R_max_n,R_max_t)-250
ax.annotate('',xy=(mid_R,M_max_t),xytext=(mid_R,M_max_n),arrowprops=dict(arrowstyle='<->',color='#660099',lw=1.8))
ax.text(mid_R-180,(M_max_n+M_max_t)/2,f'$\\Delta M$ = {(M_max_n-M_max_t):.3f} $M_\\odot$\n({(M_max_n-M_max_t)/M_max_n*100:.1f}%)',
    fontsize=9,color='#660099',ha='right',va='center',fontweight='bold',
    bbox=dict(boxstyle='round,pad=0.2',fc='#F3E8FF',ec='#660099',alpha=0.9,lw=0.6))
ax.axhline(y=M_max_n,color='#0055AA',ls=':',alpha=0.25,lw=0.8)
ax.axhline(y=M_max_t,color='#CC0000',ls=':',alpha=0.25,lw=0.8)

# RE J0317-853
ax.errorbar(RE_R,RE_M,xerr=RE_R_err,yerr=RE_M_err,fmt='*',color='#228B22',ms=16,
    mec='black',mew=0.9,ecolor='#228B22',elinewidth=1.8,capsize=5,
    label='RE J0317$-$853 (Külebi+ 2010)',zorder=8)
ax.annotate('RE J0317$-$853\n$M = 1.35 \\pm 0.03\\;M_\\odot$\n$R = 2435 \\pm 150$ km',
    xy=(RE_R,RE_M),xytext=(RE_R+1000,RE_M-0.10),fontsize=9.5,color='#228B22',fontweight='bold',
    arrowprops=dict(arrowstyle='->',color='#228B22',lw=1.3,connectionstyle='arc3,rad=0.2'),
    bbox=dict(boxstyle='round,pad=0.3',fc='#F0FFF0',ec='#228B22',alpha=0.95,lw=0.8),ha='left')
ax.axhline(y=RE_M,color='#228B22',ls='-.',alpha=0.3,lw=1.0)

if Rn_pred and Rt_pred:
    ax.plot(Rn_pred,RE_M,'s',color='#0055AA',ms=9,mec='black',mew=0.7,zorder=6)
    ax.plot(Rt_pred,RE_M,'s',color='#CC0000',ms=9,mec='black',mew=0.7,zorder=6)
    ya=RE_M-0.028
    ax.annotate('',xy=(Rt_pred,ya),xytext=(Rn_pred,ya),arrowprops=dict(arrowstyle='<->',color='#006400',lw=1.5))
    ax.text((Rn_pred+Rt_pred)/2,ya-0.022,f'$\\Delta R$ = {Rn_pred-Rt_pred:.0f} km',
        fontsize=9,color='#006400',ha='center',va='top',fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.15',fc='#E8FFE8',ec='#006400',alpha=0.9,lw=0.5))
    ax.text(Rn_pred,RE_M+0.015,'Newt.',fontsize=7.5,color='#0055AA',ha='center',fontweight='bold')
    ax.text(Rt_pred,RE_M+0.015,'GR',fontsize=7.5,color='#CC0000',ha='center',fontweight='bold')

ax.set_xlabel('Radius $R$ [km]'); ax.set_ylabel('Mass $M$ [$M_\\odot$]')
ax.set_xlim(0,5000); ax.set_ylim(1.15,1.50)
ax.legend(loc='lower left',framealpha=0.95,edgecolor='gray',fontsize=10)
ax.grid(True,alpha=0.2,ls='-',lw=0.5)
ax.text(0.97,0.04,'Chandrasekhar EOS, $\\mu_e = 2$',transform=ax.transAxes,fontsize=8.5,ha='right',va='bottom',color='gray',style='italic')
plt.tight_layout()
plt.savefig('figure_wd_RE.png',dpi=300,bbox_inches='tight',facecolor='white',edgecolor='none')
plt.savefig('figure_wd_RE.pdf',dpi=300,bbox_inches='tight',facecolor='white',edgecolor='none')
plt.close()
print("Saved: figure_wd_RE.png/pdf")
print("Done!")
