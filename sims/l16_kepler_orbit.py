"""Lecture 16: orbits under gravity (central force, conic sections)

Setup
  A small mass orbits a fixed big mass M at the origin, with mu = G M = 1 (scaled units).
  Instead of only plotting r(th) = p / (1 + e cos(th - phi)), this integrates F = m a
  directly and checks that the result IS that conic.

Equation of motion:  r'' = -mu r / |r|^3

Conserved (central + conservative force)
  h = |r x v|                            (angular momentum per unit mass)
  E = 1/2 |v|^2 - mu / |r|               (energy per unit mass)
From the initial conditions:
  p = h^2 / mu,   eccentricity vector  e = (v x h)/mu - r/|r|,   phi = angle of e
  e < 1 ellipse, e = 1 parabola, e > 1 hyperbola;  r_p = p/(1+e),  r_a = p/(1-e)

What to look for
  The integrated path lands exactly on the predicted conic. The shaded wedges are swept
  in EQUAL times and have equal areas (Kepler's 2nd law = h const). Try V0 = 1 (circle),
  1.3 (ellipse), 1.42 (just under escape, sqrt 2), 1.6 (hyperbola).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.integrate import solve_ivp

from common import animate, cli, report

MU = 1.0
R0, V0 = 1.0, 1.3     # start at (R0, 0) moving straight up at V0
FPS = 30


def rhs(t, z):
    x, y, vx, vy = z
    r3 = (x * x + y * y) ** 1.5
    return [vx, vy, -MU * x / r3, -MU * y / r3]


def orbit_elements(r, v):
    h = r[0] * v[1] - r[1] * v[0]
    e_vec = np.array([v[1] * h, -v[0] * h]) / MU - r / np.linalg.norm(r)
    return h, h * h / MU, np.linalg.norm(e_vec), np.arctan2(e_vec[1], e_vec[0])


def simulate():
    h, p, e, phi = orbit_elements(np.array([R0, 0.0]), np.array([0.0, V0]))
    if e < 1:
        a = p / (1 - e * e)
        t_end = 2 * np.pi * np.sqrt(a**3 / MU)       # exactly one period
    else:
        t_end = 12.0
    t = np.linspace(0, t_end, 400)
    sol = solve_ivp(rhs, (0, t_end), [R0, 0, 0, V0], t_eval=t, rtol=1e-11, atol=1e-13)
    return t, sol.y, (h, p, e, phi)


def main(save=None, show=True):
    t, (x, y, vx, vy), (h, p, e, phi) = simulate()
    kind = "circle" if e < 1e-6 else "ellipse" if e < 1 else "parabola" if abs(e - 1) < 1e-6 else "hyperbola"
    th = np.arctan2(y, x)
    r_pred = p / (1 + e * np.cos(th - phi))
    print(f"Lecture 16 Kepler orbit: {kind}, e = {e:.4f}, p = {p:.4f}")
    print(f"  r_p = {p / (1 + e):.4f}" + (f", r_a = {p / (1 - e):.4f}" if e < 1 else ""))
    print(f"  max |r_integrated - p/(1+e cos)| = {np.max(np.abs(np.hypot(x, y) - r_pred)):.2e}")
    report("h = |r x v|", x * vy - y * vx)
    report("energy 1/2 v^2 - mu/r", 0.5 * (vx**2 + vy**2) - MU / np.hypot(x, y))

    fig, ax = plt.subplots(figsize=(6, 6))
    tt = np.linspace(-np.pi, np.pi, 2000)
    den = 1 + e * np.cos(tt - phi)
    rr = np.where(den > 0.05, p / den, np.nan)
    ax.plot(rr * np.cos(tt), rr * np.sin(tt), "k--", lw=1, label="predicted conic")
    ax.plot(0, 0, "o", color="orange", ms=16)
    lim = 1.2 * max(np.abs(x).max(), np.abs(y).max())
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title(f"Lecture 16: {kind} (e = {e:.2f})"); ax.legend(loc="lower left", fontsize=8)
    # equal-time wedges
    n_wedges, step = 8, len(t) // 8
    for k in range(0, n_wedges, 2):
        sl = slice(k * step, (k + 1) * step + 1)
        ax.add_patch(Polygon(np.c_[np.r_[0, x[sl]], np.r_[0, y[sl]]], alpha=0.15, color="tab:blue"))
    trail, = ax.plot([], [], color="tab:blue")
    body, = ax.plot([], [], "o", color="tab:blue", ms=8)

    def update(i):
        trail.set_data(x[: i + 1], y[: i + 1]); body.set_data([x[i]], [y[i]])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
