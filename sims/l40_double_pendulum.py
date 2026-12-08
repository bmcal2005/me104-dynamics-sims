"""Lecture 40: double pendulum (Lagrange's equations)

Setup
  Point masses m1, m2 on massless rods l1, l2. Angles a1, a2 measured from straight down.
    x1 = l1 sin a1,           y1 = -l1 cos a1
    x2 = x1 + l2 sin a2,      y2 = y1 - l2 cos a2

Energies
  KE = 1/2 m1 l1^2 a1'^2 + 1/2 m2 [ l1^2 a1'^2 + l2^2 a2'^2 + 2 l1 l2 a1' a2' cos(a1 - a2) ]
  PE = -(m1 + m2) g l1 cos a1 - m2 g l2 cos a2
  L  = KE - PE,   and for each q in (a1, a2):  d/dt(dL/dq') - dL/dq = 0

The Euler-Lagrange step is done symbolically by common.lagrange_eom (sympy), so the code
mirrors the hand derivation: write KE and PE, let the method do the rest. Written out, the
result is M(a) [a1'', a2'']^T = b(a, a'), with
  M = [[(m1+m2) l1^2,            m2 l1 l2 cos(a1-a2)],
       [m2 l1 l2 cos(a1-a2),     m2 l2^2           ]]

What to look for
  KE + PE stays constant (printed). TWIN = True runs a second pendulum started 0.001 rad
  away: they track each other, then split apart completely after ~3 s. That's chaos.
"""
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from common import animate, cli, lagrange_eom, report

M1, M2, L1, L2, G = 1.0, 1.0, 1.5, 1.2, 9.81
A1_0, A2_0 = 2.4, 2.4      # rad (~137 deg): high energy, chaos shows up fast
TWIN = True
FPS, T_END = 30, 12.0


def derive():
    a1, a2, w1, w2 = sp.symbols("a1 a2 w1 w2")
    m1, m2, l1, l2, g = sp.symbols("m1 m2 l1 l2 g", positive=True)
    KE = sp.Rational(1, 2) * m1 * l1**2 * w1**2 + sp.Rational(1, 2) * m2 * (
        l1**2 * w1**2 + l2**2 * w2**2 + 2 * l1 * l2 * w1 * w2 * sp.cos(a1 - a2))
    PE = -(m1 + m2) * g * l1 * sp.cos(a1) - m2 * g * l2 * sp.cos(a2)
    return lagrange_eom(KE, PE, (a1, a2), (w1, w2), (m1, m2, l1, l2, g))


def energy(z):
    a1, a2, w1, w2 = z
    KE = 0.5 * M1 * L1**2 * w1**2 + 0.5 * M2 * (L1**2 * w1**2 + L2**2 * w2**2
                                                + 2 * L1 * L2 * w1 * w2 * np.cos(a1 - a2))
    PE = -(M1 + M2) * G * L1 * np.cos(a1) - M2 * G * L2 * np.cos(a2)
    return KE + PE


def simulate(a1_0=None, a2_0=None):
    a1_0 = A1_0 if a1_0 is None else a1_0
    a2_0 = A2_0 if a2_0 is None else a2_0
    accel = derive()
    rhs = lambda t, z: np.r_[z[2:], accel(z[:2], z[2:], M1, M2, L1, L2, G)]
    t = np.linspace(0, T_END, int(T_END * FPS))
    return t, solve_ivp(rhs, (0, T_END), [a1_0, a2_0, 0, 0], t_eval=t, rtol=1e-10, atol=1e-12).y


def xy(z):
    a1, a2 = z[0], z[1]
    x1, y1 = L1 * np.sin(a1), -L1 * np.cos(a1)
    return x1, y1, x1 + L2 * np.sin(a2), y1 - L2 * np.cos(a2)


def main(save=None, show=True):
    t, z = simulate()
    print("Lecture 40 double pendulum")
    report("KE + PE", energy(z))
    runs = [z]
    if TWIN:
        _, z2 = simulate(A1_0 + 1e-3)
        runs.append(z2)
        sep = np.hypot(*(np.array(xy(z)[2:]) - np.array(xy(z2)[2:])))
        split = t[np.argmax(sep > 0.5)] if (sep > 0.5).any() else None
        print(f"  twin started 0.001 rad away; tips more than 0.5 m apart after t = {split:.1f} s"
              if split else "  twins never separated by 0.5 m")

    fig, ax = plt.subplots(figsize=(6, 6))
    lim = (L1 + L2) * 1.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title("Lecture 40: double pendulum" + (" (twin started 0.001 rad off)" if TWIN else ""))
    colors = ["tab:blue", "tab:orange"]
    arts = []
    for k, zz in enumerate(runs):
        trace, = ax.plot([], [], color=colors[k], lw=0.8, alpha=0.7)
        rods, = ax.plot([], [], "-o", color=colors[k], lw=2, ms=8, alpha=1 if k == 0 else 0.8)
        arts.append((xy(zz), trace, rods))
    tail = 3 * FPS

    def update(i):
        for (x1, y1, x2, y2), trace, rods in arts:
            rods.set_data([0, x1[i], x2[i]], [0, y1[i], y2[i]])
            trace.set_data(x2[max(0, i - tail): i + 1], y2[max(0, i - tail): i + 1])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
