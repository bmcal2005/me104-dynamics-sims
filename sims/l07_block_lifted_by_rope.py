"""Lecture 7: lifting a block with a rope over two supports (constant tension)

Setup
  A rope is tied to a wall at (-D, 0), runs down through a ring on the block, and up
  over a pulley at (D, 0). You hold the free end with constant tension T. The block
  hangs on the centerline x = 0 at height y (y < 0 below the supports).

Newton (y direction): each rope segment pulls with T toward its support, and the vertical
  part of each is T (-y) / sqrt(y^2 + D^2). Two segments:
    M y'' = -M g - 2 T y / sqrt(y^2 + D^2)

Energy (work-energy, like in lecture)
  You pull in rope; the length on the block side is 2 sqrt(y^2 + D^2), so the work done
  by T from the start is W = 2 T (sqrt(L^2 + D^2) - sqrt(y^2 + D^2)).
    KE + PE_gravity - W = const
  Reaching y = 0 (level with the supports) needs W >= M g L:
    T_min = M g L / (2 (sqrt(L^2 + D^2) - D))

What to look for
  At T = T_min the block creeps up and stops exactly at y = 0. Change TENSION_FACTOR:
  below 1 it oscillates and never reaches the top, above 1 it shoots through.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli, report

M, G, D, L = 2.0, 9.81, 5.0, 4.0
TENSION_FACTOR = 1.15
T_MIN = M * G * L / (2 * (np.sqrt(L**2 + D**2) - D))
T = TENSION_FACTOR * T_MIN
FPS, T_END = 30, 4.0


def rhs(t, z):
    y, yd = z
    return [yd, -G - 2 * T * y / (M * np.sqrt(y**2 + D**2))]


def simulate():
    t = np.linspace(0, T_END, int(T_END * FPS))
    sol = solve_ivp(rhs, (0, T_END), [-L, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
    y, yd = sol.y
    work = 2 * T * (np.sqrt(L**2 + D**2) - np.sqrt(y**2 + D**2))
    E = 0.5 * M * yd**2 + M * G * y - work
    return t, y, E


def main(save=None, show=True):
    t, y, E = simulate()
    print(f"Lecture 7 block lifted by rope   (T_min = {T_MIN:.2f} N, using T = {T:.2f} N)")
    report("KE + PE - work by T", E)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    lo, hi = min(y.min(), -L) - 1, max(y.max(), 0) + 1.5
    ax.set_xlim(-D - 1, D + 1); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.plot(-D, 0, "ks", ms=10); ax.plot(D, 0, "o", ms=12, color="0.4")
    ax.set_title(f"Lecture 7: T = {TENSION_FACTOR:.2f} x T_min")
    rope, = ax.plot([], [], "b-", lw=1.5)
    block, = ax.plot([], [], "s", ms=20, color="tab:red")
    txt = ax.text(0.02, 0.95, "", transform=ax.transAxes)

    def update(i):
        rope.set_data([-D, 0, D, D], [0, y[i], 0, -1.0])
        block.set_data([0], [y[i]])
        txt.set_text(f"t = {t[i]:.2f} s   y = {y[i]:+.2f} m")

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
