# Newtonian Limit of General Relativity — figure code

Python source accompanying the BSc senior project

> **Recovering Newtonian Gravity from General Relativity: The Weak-Field, Slow-Motion Limit of the Geodesic Equation and the Einstein Field Equations**

Author: **Efate Eshine Hankalo**
Department of Physics, Addis Ababa University
May 2026

## Contents

- `plots.py` — generates both figures of the report.
  - **Figure 1** (`fig1_effective_potential.png`): Effective potential for a test particle in the Newtonian and Schwarzschild geometries, with specific angular momentum L = 4M.
  - **Figure 2** (`fig2_orbits.png`): Bound test-particle orbits in two regimes — weak field (pericentre 50M) and strong field (pericentre 10M).
- `fig1_effective_potential.png`, `fig2_orbits.png` — generated figures, included for convenience.

## Conventions

Geometrized units `G = c = M = 1` are used throughout, matching the conventions of the report. In these units, distances are measured in units of `M` and the Schwarzschild radius is `r_s = 2`.

## Usage

```bash
pip install numpy scipy matplotlib
python3 plots.py
```

Output:
- Two PNG figures saved in the working directory.
- Numerical perihelion precession printed to stdout, alongside the post-Newtonian prediction `6π/L²`.

## Numerical method

Orbit integration uses `scipy.integrate.solve_ivp` (Runge–Kutta 4(5), adaptive step) with `rtol = 1e-10` and `atol = 1e-12`. The Binet equation is integrated in φ rather than time, giving a clean 1D radial trajectory.

## References

Misner, C.W., Thorne, K.S., & Wheeler, J.A. (1973). *Gravitation*. W.H. Freeman, San Francisco.
