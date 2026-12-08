"""PSET 1, problem 5: fireworks with quadratic air drag

Setup
  Sparks of mass m leave the origin at speed v0, at angles from 45 to 135 deg.
  Drag opposes the velocity and grows with speed squared: F_drag = -c |v| v

Equations (Cartesian, no closed form once drag is in)
  m x'' = -c |v| x'
  m y'' = -c |v| y' - m g

Check: with c = 0 the solver should reproduce the textbook parabola
  x = v0 cos(th) t,   y = v0 sin(th) t - 1/2 g t^2

What to look for
  Two drag levels side by side. More drag: shorter, lopsided arcs that come down steeper
  than they went up. The best launch angle for distance also drops below 45 deg
  (with c = 0.001 a 40-deg shot beats 45 deg).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli

V0, G, M = 10.0, 9.81, 0.010
DRAGS = [0.001, 0.01]
ANGLES = np.radians(np.linspace(45, 135, 8))
FPS, T_END = 30, 2.0


def fly(c, th, t):
    def rhs(_, z):
        sp = np.hypot(z[2], z[3])
        return [z[2], z[3], -c / M * sp * z[2], -c / M * sp * z[3] - G]
    return solve_ivp(rhs, (0, t[-1]), [0, 0, V0 * np.cos(th), V0 * np.sin(th)],
                     t_eval=t, rtol=1e-10, atol=1e-12).y[:2]


def main(save=None, show=True):
    t = np.linspace(0, T_END, int(T_END * FPS * 2))
    x, y = fly(0.0, ANGLES[0], t)
    err = np.max(np.hypot(x - V0 * np.cos(ANGLES[0]) * t, y - (V0 * np.sin(ANGLES[0]) * t - 0.5 * G * t**2)))
    print("PSET 1 fireworks")
    print(f"  c = 0 check vs parabola: max error {err:.2e} m")
    paths = {c: [fly(c, th, t) for th in ANGLES] for c in DRAGS}
    for c in DRAGS:
        print(f"  c = {c}: highest spark {max(p[1].max() for p in paths[c]):.2f} m")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_xlim(-8, 8); ax.set_ylim(-0.5, 5.5); ax.set_aspect("equal")
    ax.axhline(0, color="k", lw=1)
    ax.set_title("PSET 1: fireworks with quadratic drag")
    styles = {DRAGS[0]: dict(color="tab:red"), DRAGS[1]: dict(color="k", ls="--")}
    lines = {c: [ax.plot([], [], lw=1.2, **styles[c])[0] for _ in ANGLES] for c in DRAGS}
    for c in DRAGS:
        lines[c][0].set_label(f"c = {c} kg/m")
    ax.legend(loc="upper right", fontsize=8)

    def update(i):
        for c in DRAGS:
            for ln, (px, py) in zip(lines[c], paths[c]):
                keep = py[: i + 1] >= 0
                ln.set_data(px[: i + 1][keep], py[: i + 1][keep])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
