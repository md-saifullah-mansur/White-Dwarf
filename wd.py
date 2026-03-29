"""
White Dwarf Mass-Radius Relation: GR (TOV) vs Newtonian
ZOOMED into the peak region (R = 0-5000 km) where GR corrections are visible.

Run:  python figure_wd.py
Output: figure_wd.png (300 DPI, ready for conference abstract)

Requirements: pip install numpy matplotlib scipy
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 12,
    'axes.labelsize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
})

# ============================================================
# Physical constants (CGS)
# ============================================================
G     = 6.67430e-8
c     = 2.99792458e10
h     = 6.62607015e-27
hbar  = h / (2 * np.pi)
m_e   = 9.1093837e-28
m_H   = 1.6726219e-24
M_sun = 1.989e33
pi    = np.pi
mu_e  = 2.0

# ============================================================
# Chandrasekhar EOS
# ============================================================
A_press = (pi * m_e**4 * c**5) / (3 * h**3)

def chandrasekhar_f(x):
    return x * (2*x**2 - 3) * np.sqrt(1 + x**2) + 3 * np.arcsinh(x)

def pressure_from_x(x):
    return A_press * chandrasekhar_f(x)

def mass_density_from_x(x):
    return (8 * pi / 3) * (m_e * c / h)**3 * mu_e * m_H * x**3

def x_from_density(rho):
    coeff = (8 * pi / 3) * (m_e * c / h)**3 * mu_e * m_H
    return (rho / coeff)**(1.0/3.0)

def pressure_from_density(rho):
    x = x_from_density(rho)
    return pressure_from_x(x)

def density_from_pressure(P):
    if P <= 0:
        return 0.0
    x_lo, x_hi = 1e-10, 1e4
    for _ in range(200):
        x_mid = 0.5 * (x_lo + x_hi)
        P_mid = pressure_from_x(x_mid)
        if P_mid < P:
            x_lo = x_mid
        else:
            x_hi = x_mid
        if (x_hi - x_lo) / x_mid < 1e-12:
            break
    return mass_density_from_x(0.5 * (x_lo + x_hi))

# ============================================================
# Newtonian hydrostatic equilibrium
# ============================================================
def newtonian_rhs(r, y):
    P, m = y
    if P <= 0:
        return [0.0, 0.0]
    rho = density_from_pressure(P)
    if rho <= 0:
        return [0.0, 0.0]
    dPdr = -G * m * rho / r**2
    dmdr = 4 * pi * r**2 * rho
    return [dPdr, dmdr]

# ============================================================
# TOV equation
# ============================================================
def tov_rhs(r, y):
    P, m = y
    if P <= 0:
        return [0.0, 0.0]
    rho = density_from_pressure(P)
    if rho <= 0:
        return [0.0, 0.0]
    rho_eff = rho + P / c**2
    m_eff   = m + 4 * pi * r**3 * P / c**2
    metric  = 1.0 - 2 * G * m / (r * c**2)
    if metric <= 0:
        return [0.0, 0.0]
    dPdr = -G * rho_eff * m_eff / (r**2 * metric)
    dmdr = 4 * pi * r**2 * rho
    return [dPdr, dmdr]

# ============================================================
# Solver
# ============================================================
def solve_star(rho_c, use_tov=True):
    P_c = pressure_from_density(rho_c)
    r_start = 1e2
    m_start = (4.0/3.0) * pi * r_start**3 * rho_c
    y0 = [P_c, m_start]
    rhs = tov_rhs if use_tov else newtonian_rhs

    def surface_event(r, y):
        return y[0] - P_c * 1e-10
    surface_event.terminal = True
    surface_event.direction = -1

    sol = solve_ivp(rhs, [r_start, 5e9], y0, method='RK45',
                    events=surface_event, max_step=1e6, rtol=1e-10, atol=1e-10)

    if sol.t_events[0].size > 0:
        R = sol.t_events[0][0]
        M = sol.y_events[0][0][1]
    else:
        R = sol.t[-1]
        M = sol.y[1, -1]
    return M / M_sun, R / 1e5  # M_sun and km

# ============================================================
# Compute
# ============================================================
print("Computing mass-radius relations (120 models each)...")
rho_c_array = np.logspace(4.5, 11.2, 120)

M_newton, R_newton = [], []
M_tov, R_tov = [], []

for i, rho_c in enumerate(rho_c_array):
    if (i+1) % 30 == 0:
        print(f"  {i+1}/120  rho_c = {rho_c:.2e} g/cm^3")
    try:
        mn, rn = solve_star(rho_c, use_tov=False)
        M_newton.append(mn); R_newton.append(rn)
    except:
        M_newton.append(np.nan); R_newton.append(np.nan)
    try:
        mt, rt = solve_star(rho_c, use_tov=True)
        M_tov.append(mt); R_tov.append(rt)
    except:
        M_tov.append(np.nan); R_tov.append(np.nan)

M_newton = np.array(M_newton); R_newton = np.array(R_newton)
M_tov = np.array(M_tov); R_tov = np.array(R_tov)

valid_n = np.isfinite(M_newton) & (R_newton > 0) & (M_newton > 0)
valid_t = np.isfinite(M_tov) & (R_tov > 0) & (M_tov > 0)

M_max_n = np.nanmax(M_newton[valid_n])
idx_n = np.nanargmax(M_newton[valid_n])
R_max_n = R_newton[valid_n][idx_n]

M_max_t = np.nanmax(M_tov[valid_t])
idx_t = np.nanargmax(M_tov[valid_t])
R_max_t = R_tov[valid_t][idx_t]

print(f"\nNewtonian:  M_max = {M_max_n:.4f} M_sun  at R = {R_max_n:.0f} km")
print(f"GR (TOV):   M_max = {M_max_t:.4f} M_sun  at R = {R_max_t:.0f} km")
print(f"Difference: {(M_max_n - M_max_t)/M_max_n*100:.2f}%")

# ============================================================
# FIGURE — Zoomed into peak region
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))

# Filter to zoomed range (R < 5000 km)
mask_n = valid_n & (R_newton < 5000) & (R_newton > 50)
mask_t = valid_t & (R_tov < 5000) & (R_tov > 50)

# Plot curves with distinct styles
ax.plot(R_newton[mask_n], M_newton[mask_n],
        color='#0055AA', linestyle='--', linewidth=2.2,
        label='Newtonian (Chandrasekhar)')
ax.plot(R_tov[mask_t], M_tov[mask_t],
        color='#CC0000', linestyle='-', linewidth=2.2,
        label='General Relativity (TOV)')

# Mark maximum mass points with clear markers
ax.plot(R_max_n, M_max_n, '^', color='#0055AA', markersize=10,
        markeredgecolor='black', markeredgewidth=0.8, zorder=5)
ax.plot(R_max_t, M_max_t, 'v', color='#CC0000', markersize=10,
        markeredgecolor='black', markeredgewidth=0.8, zorder=5)

# Clean annotations — placed to avoid any overlap
ax.annotate(
    f'$M_{{\\rm max}}^{{\\rm Newt}}$ = {M_max_n:.3f} $M_\\odot$',
    xy=(R_max_n, M_max_n),
    xytext=(R_max_n + 1200, M_max_n + 0.015),
    fontsize=10.5, color='#0055AA', fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='#0055AA', lw=1.3,
                    connectionstyle='arc3,rad=-0.15'),
    bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
              edgecolor='#0055AA', alpha=0.95, linewidth=0.8)
)

ax.annotate(
    f'$M_{{\\rm max}}^{{\\rm GR}}$ = {M_max_t:.3f} $M_\\odot$',
    xy=(R_max_t, M_max_t),
    xytext=(R_max_t + 1500, M_max_t - 0.045),
    fontsize=10.5, color='#CC0000', fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='#CC0000', lw=1.3,
                    connectionstyle='arc3,rad=0.15'),
    bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
              edgecolor='#CC0000', alpha=0.95, linewidth=0.8)
)

# Double-headed arrow showing the mass difference
mid_R = min(R_max_n, R_max_t) - 250
ax.annotate('', xy=(mid_R, M_max_t), xytext=(mid_R, M_max_n),
            arrowprops=dict(arrowstyle='<->', color='#660099', lw=1.8))
ax.text(mid_R - 180, (M_max_n + M_max_t)/2,
        f'$\\Delta M$ = {(M_max_n - M_max_t):.3f} $M_\\odot$\n({(M_max_n-M_max_t)/M_max_n*100:.1f}%)',
        fontsize=9, color='#660099', ha='right', va='center',
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#F3E8FF',
                  edgecolor='#660099', alpha=0.9, linewidth=0.6))

# Horizontal reference lines (subtle)
ax.axhline(y=M_max_n, color='#0055AA', linestyle=':', alpha=0.25, linewidth=0.8)
ax.axhline(y=M_max_t, color='#CC0000', linestyle=':', alpha=0.25, linewidth=0.8)

# Axis labels
ax.set_xlabel('Radius $R$ [km]')
ax.set_ylabel('Mass $M$ [$M_\\odot$]')

# Set axis limits — zoomed to show the peak region clearly
ax.set_xlim(0, 5000)
ax.set_ylim(1.15, 1.50)

# Legend — clean position
ax.legend(loc='lower left', framealpha=0.95, edgecolor='gray',
          fontsize=10.5)

# Grid
ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)

# EOS info — small, unobtrusive
ax.text(0.97, 0.04,
        'Chandrasekhar EOS, $\\mu_e = 2$',
        transform=ax.transAxes, fontsize=8.5, ha='right', va='bottom',
        color='gray', style='italic')

plt.tight_layout()

# Save at high DPI for embedding in Word
plt.savefig('figure_wd.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('figure_wd.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')

print("\nSaved: figure_wd.png  and  figure_wd.pdf")
print("Done!")