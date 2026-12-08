"""PSET 6: triple pendulum (Lagrange's equations)

Setup
  Three point masses on massless rods hanging in a chain:
    masses  mA = m,  mB = 2m,  mC = 3m
    rods    lA = l,  lB = 2l,  lC = 3l
  Angles a1, a2, a3 from straight down.
    A = lA (sin a1, -cos a1),  B = A + lB (sin a2, -cos a2),  C = B + lC (sin a3, -cos a3)

Energies
  KE = 1/2 (mA |vA|^2 + mB |vB|^2 + mC |vC|^2)
  PE = mA g yA + mB g yB + mC g yC
Here the velocities are built by differentiating the positions in sympy, so the code is
literally "positions -> KE, PE -> Lagrange", the same steps as on paper.

What to look for
  KE + PE stays constant. Notice the heavy bottom mass (3m on the longest rod) dominates:
  the upper links get whipped around by it.
"""
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from common import animate, cli, lagrange_eom, report

M, L, G = 1.0, 0.5, 9.81
A0 = [np.pi / 3, np.pi / 2, 2 * np.pi / 3]
FPS, T_END = 30, 10.0
MASSES = np.array([1, 2, 3]) * M
LENGTHS = np.array([1, 2, 3]) * L


def derive():
    a = sp.symbols("a1:4")
    w = sp.symbols("w1:4")
    g = sp.Symbol("g")
    ms = [sp.nsimplify(v) for v in MASSES]
    ls = [sp.nsimplify(v) for v in LENGTHS]
    x = y = 0
    KE = PE = 0
    for i in range(3):
        x += ls[i] * sp.sin(a[i]); y -= ls[i] * sp.cos(a[i])
        # velocity by chain rule: d/dt f(a) = sum df/da_j * w_j
        vx = sum(sp.diff(x, a[j]) * w[j] for j in range(3))
        vy = sum(sp.diff(y, a[j]) * w[j] for j in range(3))
        KE += sp.Rational(1, 2) * ms[i] * (vx**2 + vy**2)
        PE += ms[i] * g * y
    return lagrange_eom(sp.simplify(KE), PE, a, w, (g,))


def positions(z):
    xs, ys = [np.zeros_like(z[0])], [np.zeros_like(z[0])]
    for i in range(3):
        xs.append(xs[-1] + LENGTHS[i] * np.sin(z[i]))
        ys.append(ys[-1] - LENGTHS[i] * np.cos(z[i]))
    return np.array(xs), np.array(ys)


def main(save=None, show=True):
    accel = derive()
    rhs = lambda t, z: np.r_[z[3:], accel(z[:3], z[3:], G)]
    t = np.linspace(0, T_END, int(T_END * FPS))
    z = solve_ivp(rhs, (0, T_END), [*A0, 0, 0, 0], t_eval=t, rtol=1e-10, atol=1e-12).y
    xs, ys = positions(z)
    # energy check: rebuild each mass's velocity from the angular rates
    vx = np.zeros_like(z[0]); vy = np.zeros_like(z[0]); E = np.zeros_like(z[0])
    for i in range(3):
        vx = vx + LENGTHS[i] * np.cos(z[i]) * z[3 + i]
        vy = vy + LENGTHS[i] * np.sin(z[i]) * z[3 + i]
        E += 0.5 * MASSES[i] * (vx**2 + vy**2) + MASSES[i] * G * ys[i + 1]
    print("PSET 6 triple pendulum")
    report("KE + PE", E)

    fig, ax = plt.subplots(figsize=(6, 6))
    lim = LENGTHS.sum() * 1.05
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title("PSET 6: triple pendulum (m, 2m, 3m on l, 2l, 3l)")
    trace, = ax.plot([], [], color="tab:green", lw=0.8)
    rods, = ax.plot([], [], "k-", lw=2)
    dots = [ax.plot([], [], "o", ms=5 + 3 * k, color=c)[0]
            for k, c in enumerate(["tab:red", "tab:blue", "tab:green"])]

    def update(i):
        rods.set_data(xs[:, i], ys[:, i])
        for k in range(3):
            dots[k].set_data([xs[k + 1, i]], [ys[k + 1, i]])
        lo = max(0, i - 3 * FPS)
        trace.set_data(xs[3, lo:i + 1], ys[3, lo:i + 1])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
