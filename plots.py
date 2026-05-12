"""
plots.py — Figures for the senior project
"Recovering Newtonian Gravity from General Relativity"

Author: Efate Eshine Hankalo

Generates two figures used in the report:
  Fig 1: Effective potential V_eff(r) — Newtonian vs Schwarzschild
  Fig 2: Bound orbit comparison in (x, y) — weak field (overlap)
         and strong field (perihelion precession)

Conventions:
    Geometrized units G = c = M = 1 are used throughout, matching
    the convention used in the report. In these units distances are
    measured in units of M and the Schwarzschild radius is r_s = 2.

Dependencies:
    numpy, scipy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ----------------------------------------------------------------------
# Figure 1 : Effective potentials
# ----------------------------------------------------------------------
# In geometrized units (G = c = M = 1):
#   V_N(r) / m  = -1/r + L^2 / (2 r^2)
#   V_S(r) / m  = -1/r + L^2 / (2 r^2)  -  L^2 / r^3
# where L is the specific angular momentum.

L = 4.0                                      # specific angular momentum
r = np.linspace(2.05, 30.0, 2000)

V_N = -1.0/r + 0.5 * L**2 / r**2
V_S = -1.0/r + 0.5 * L**2 / r**2 - L**2 / r**3

fig, ax = plt.subplots(figsize=(6.0, 4.0))
ax.plot(r, V_N, label="Newtonian", linewidth=2)
ax.plot(r, V_S, label="Schwarzschild", linewidth=2, linestyle="--")
ax.axhline(0.0, color="grey", linewidth=0.5)
ax.axvline(2.0, color="red", linewidth=0.5, linestyle=":",
           label=r"$r_s = 2M$")
ax.set_xlabel(r"$r \;/\; M$")
ax.set_ylabel(r"$V_{\mathrm{eff}}(r)\;/\;m$")
ax.set_title("Effective potential: Newtonian vs Schwarzschild")
ax.set_ylim(-0.1, 0.15)
ax.set_xlim(0, 30)
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig1_effective_potential.png", dpi=200)
plt.close(fig)
print("Saved fig1_effective_potential.png")

# ----------------------------------------------------------------------
# Figure 2 : Orbit comparison
# ----------------------------------------------------------------------
# Newtonian orbit (Binet equation) in plane polar (r, phi):
#   d^2 u / dphi^2  +  u  =  GM / L^2,        u = 1/r
# Schwarzschild orbit:
#   d^2 u / dphi^2  +  u  =  GM / L^2  +  3 GM u^2
# (geometrized units: GM = 1)

# (a) WEAK FIELD : large pericentre, both orbits should overlap
# For a bound elliptic orbit started at pericentre: 1 < u0 * L^2 < 2.
L_weak = 8.0
def newton_rhs_w(phi, y):
    u, v = y
    return [v, 1.0/L_weak**2 - u]
def schwarz_rhs_w(phi, y):
    u, v = y
    return [v, 1.0/L_weak**2 - u + 3.0 * u**2]

# r_peri = 50 M  -> u0*L^2 = 1.28 (e = 0.28), well outside r_s = 2.
u0_w = 1.0/50.0
phi_span_w = (0.0, 6.0 * np.pi)
phi_eval_w = np.linspace(*phi_span_w, 4000)

solN_w = solve_ivp(newton_rhs_w,  phi_span_w, [u0_w, 0.0],
                   t_eval=phi_eval_w, rtol=1e-10, atol=1e-12)
solS_w = solve_ivp(schwarz_rhs_w, phi_span_w, [u0_w, 0.0],
                   t_eval=phi_eval_w, rtol=1e-10, atol=1e-12)

rN_w = 1.0/solN_w.y[0]
rS_w = 1.0/solS_w.y[0]
xN_w, yN_w = rN_w*np.cos(solN_w.t), rN_w*np.sin(solN_w.t)
xS_w, yS_w = rS_w*np.cos(solS_w.t), rS_w*np.sin(solS_w.t)

# (b) STRONG FIELD : small pericentre, Schwarzschild precesses
L_strong = 4.0
def newton_rhs_s(phi, y):
    u, v = y
    return [v, 1.0/L_strong**2 - u]
def schwarz_rhs_s(phi, y):
    u, v = y
    return [v, 1.0/L_strong**2 - u + 3.0 * u**2]

u0_s = 1.0/10.0                     # r_peri = 10 M -> u0*L^2 = 1.6 (e=0.6)
phi_span_s = (0.0, 8.0 * np.pi)
phi_eval_s = np.linspace(*phi_span_s, 6000)

solN_s = solve_ivp(newton_rhs_s,  phi_span_s, [u0_s, 0.0],
                   t_eval=phi_eval_s, rtol=1e-10, atol=1e-12)
solS_s = solve_ivp(schwarz_rhs_s, phi_span_s, [u0_s, 0.0],
                   t_eval=phi_eval_s, rtol=1e-10, atol=1e-12)

rN_s = 1.0/solN_s.y[0]
rS_s = 1.0/solS_s.y[0]
xN_s, yN_s = rN_s*np.cos(solN_s.t), rN_s*np.sin(solN_s.t)
xS_s, yS_s = rS_s*np.cos(solS_s.t), rS_s*np.sin(solS_s.t)

fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))

ax = axes[0]
ax.plot(xN_w, yN_w, label="Newtonian (Kepler)", linewidth=1.4)
ax.plot(xS_w, yS_w, label="Schwarzschild geodesic",
        linewidth=1.4, linestyle="--")
ax.scatter([0],[0], color="black", s=18, zorder=5)
ax.set_aspect("equal")
ax.set_title(r"(a) Weak field: $r_\mathrm{peri}=50\,M$")
ax.set_xlabel(r"$x\;/\;M$")
ax.set_ylabel(r"$y\;/\;M$")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(xN_s, yN_s, label="Newtonian (Kepler)", linewidth=1.2)
ax.plot(xS_s, yS_s, label="Schwarzschild geodesic",
        linewidth=1.2, linestyle="--")
ax.scatter([0],[0], color="black", s=18, zorder=5)
ax.set_aspect("equal")
ax.set_title(r"(b) Strong field: $r_\mathrm{peri}=10\,M$")
ax.set_xlabel(r"$x\;/\;M$")
ax.set_ylabel(r"$y\;/\;M$")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)

fig.suptitle("Bound orbits: Newtonian Kepler vs Schwarzschild geodesic")
fig.tight_layout()
fig.savefig("fig2_orbits.png", dpi=200)
plt.close(fig)
print("Saved fig2_orbits.png")

# ---- numerical perihelion precession in strong-field case ----
u_s = solS_s.y[0]
peri_indices = []
for i in range(1, len(u_s)-1):
    if u_s[i] > u_s[i-1] and u_s[i] > u_s[i+1]:
        peri_indices.append(i)
if len(peri_indices) >= 2:
    delta_phi = solS_s.t[peri_indices[1]] - solS_s.t[peri_indices[0]]
    precession_per_orbit = delta_phi - 2.0*np.pi
    # GR prediction: 6 pi GM / L^2 per orbit (geometrized units: 6 pi / L^2)
    predicted = 6.0 * np.pi / L_strong**2
    print(f"Numerical precession per orbit : {precession_per_orbit:.4f} rad")
    print(f"GR prediction 6 pi / L^2       : {predicted:.4f} rad")
