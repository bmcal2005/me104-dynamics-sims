"""Lecture 14: pinned bar with a spring and a constant-tension rope (moment balance / energy)

Setup (horizontal plane, so no gravity)
  Massless bar of length R pinned at O, point mass m at its tip: r = R (cos th, sin th).
  A spring (k, rest length l0) connects the tip to a fixed anchor r0.
  A rope from the tip runs over a fixed pulley at r1 and is pulled with constant tension T.

Angular momentum about O (O is fixed):  dH_O/dt = sum of moments
  H_O = m R^2 th'   ->   m R^2 th'' = R e_th . (F_spring + F_rope)
  F_spring = -k (|r - r0| - l0) (r - r0)/|r - r0|
  F_rope   =  T (r1 - r)/|r1 - r|

Energy check: a constant-magnitude force always pointing at a fixed point is conservative,
with PE_T = T |r1 - r| (pulling in rope = losing potential). So
  KE + PE = 1/2 m R^2 th'^2 + 1/2 k (|r - r0| - l0)^2 + T |r1 - r|   is conserved.

What to look for
  Starting at 10 deg, the bar swings all the way round to ~232 deg and back. There's no
  damping, so it keeps oscillating about the angle where the spring and rope moments cancel.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli, report

M, R, K, L0, T = 2.0, 1.5, 50.0, 0.5, 15.0
R_ANCHOR = np.array([-1.0, 1.0])
R_PULLEY = np.array([2.0, 2.0])
TH0 = np.radians(10)
FPS, T_END = 30, 6.0


def tip(th):
    return R * np.array([np.cos(th), np.sin(th)])


def rhs(t, z):
    th, thd = z
    r = tip(th)
    e_th = np.array([-np.sin(th), np.cos(th)])
    d = r - R_ANCHOR
    Fs = -K * (np.linalg.norm(d) - L0) * d / np.linalg.norm(d)
    rope = R_PULLEY - r
    Ft = T * rope / np.linalg.norm(rope)
    return [thd, R * e_th @ (Fs + Ft) / (M * R**2)]


def simulate():
    t = np.linspace(0, T_END, int(T_END * FPS))
    th, thd = solve_ivp(rhs, (0, T_END), [TH0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12).y
    E = []
    for a, ad in zip(th, thd):
        r = tip(a)
        E.append(0.5 * M * R**2 * ad**2 + 0.5 * K * (np.linalg.norm(r - R_ANCHOR) - L0) ** 2
                 + T * np.linalg.norm(R_PULLEY - r))
    return t, th, np.array(E)


def main(save=None, show=True):
    t, th, E = simulate()
    print("Lecture 14 bar + spring + rope")
    report("KE + PE (spring + rope)", E)
    print(f"  swings between {np.degrees(th.min()):.1f} and {np.degrees(th.max()):.1f} deg")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(-2, 2.6); ax.set_ylim(-1.8, 2.6); ax.set_aspect("equal")
    ax.set_title("Lecture 14: bar, spring and rope")
    ax.plot(0, 0, "ko"); ax.plot(*R_ANCHOR, "k^", ms=10); ax.plot(*R_PULLEY, "o", ms=12, color="0.4")
    bar, = ax.plot([], [], "k-", lw=4)
    spring, = ax.plot([], [], "--", color="tab:green", lw=2)
    rope, = ax.plot([], [], "b-", lw=1.5)
    mass, = ax.plot([], [], "o", color="tab:red", ms=12)
    txt = ax.text(0.02, 0.95, "", transform=ax.transAxes)

    def update(i):
        r = tip(th[i])
        bar.set_data([0, r[0]], [0, r[1]])
        spring.set_data([R_ANCHOR[0], r[0]], [R_ANCHOR[1], r[1]])
        rope.set_data([r[0], R_PULLEY[0]], [r[1], R_PULLEY[1]])
        mass.set_data([r[0]], [r[1]])
        txt.set_text(f"t = {t[i]:.2f} s   th = {np.degrees(th[i]):.0f} deg")

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
