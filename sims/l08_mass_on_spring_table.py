"""Lecture 8: mass on a frictionless table, tied to a spring anchored at the origin

Setup
  Spring stiffness k, rest length l0, anchored at O. Mass m slides on a horizontal table.
  Polar coordinates (r, th) about O.

Newton in polar
  e_r:      m (r'' - r th'^2) = -k (r - l0)
  e_theta:  m (r th'' + 2 r' th') = 0     (no tangential force)

  The e_theta equation is d/dt (m r^2 th') / r = 0, so the angular momentum about O,
  H = m r^2 th', is conserved. The spring is conservative, so
  KE + PE = 1/2 m (r'^2 + r^2 th'^2) + 1/2 k (r - l0)^2 is conserved too.

What to look for
  A rosette: r oscillates while the mass sweeps around, and it speeds up (th' grows)
  whenever r shrinks, which is H = const in action. Both checks are printed.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli, report

M, K, L0 = 1.0, 100.0, 1.8
R0, VX0, VY0 = 1.5, 1.0, 0.5     # start on the x axis at r = 1.5 m
FPS, T_END = 30, 6.0


def rhs(t, z):
    r, rd, th, thd = z
    return [rd, r * thd**2 - K / M * (r - L0), thd, -2 * rd * thd / r]


def simulate():
    t = np.linspace(0, T_END, int(T_END * FPS * 2))
    z0 = [R0, VX0, 0.0, VY0 / R0]
    r, rd, th, thd = solve_ivp(rhs, (0, T_END), z0, t_eval=t, rtol=1e-10, atol=1e-12).y
    H = M * r**2 * thd
    E = 0.5 * M * (rd**2 + r**2 * thd**2) + 0.5 * K * (r - L0) ** 2
    return t, r, th, H, E


def main(save=None, show=True):
    t, r, th, H, E = simulate()
    print("Lecture 8 mass on a spring (table top)")
    report("angular momentum H", H)
    report("KE + PE", E)

    x, y = r * np.cos(th), r * np.sin(th)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    lim = r.max() * 1.2
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.plot(0, 0, "k^", ms=10)
    ax.set_title("Lecture 8: mass on a spring")
    trail, = ax.plot([], [], color="tab:blue", lw=0.8, alpha=0.6)
    spring, = ax.plot([], [], "k-", lw=1)
    mass, = ax.plot([], [], "o", color="tab:red", ms=12)
    frames = range(0, len(t), 2)

    def zigzag(xe, ye, n=14):
        s = np.linspace(0, 1, 2 * n + 1)
        ux, uy = xe, ye
        L = np.hypot(ux, uy)
        px, py = -uy / L, ux / L
        off = 0.06 * np.r_[0, np.tile([1, -1], n)[: 2 * n - 1], 0]
        return s * ux + off * px, s * uy + off * py

    def update(k):
        i = frames[k]
        trail.set_data(x[: i + 1], y[: i + 1])
        spring.set_data(*zigzag(x[i], y[i]))
        mass.set_data([x[i]], [y[i]])

    animate(fig, update, len(frames), FPS, save, show)


if __name__ == "__main__":
    cli(main)
