"""PSET 6: two cylinders rolling inside a half-pipe, joined by a spring (Lagrange)

Setup
  Half-pipe of radius R. Two solid cylinders (mass m, radius r) roll without slipping on
  the inside. Their centers are linked by a spring (stiffness k, rest length l).
  Generalized coordinates: alpha, beta = angle of each cylinder's center from the bottom.

Kinematics: the CENTER of each cylinder moves on a circle of radius (R - r), not R.
  center A = (R - r)(sin alpha, -cos alpha),   speed (R - r) alpha'
  Rolling inside the pipe:  spin rate = (R - r)/r * alpha'

Energies (each cylinder: translation + spin, with I = 1/2 m r^2)
  KE_A = 1/2 m (R-r)^2 alpha'^2 + 1/2 (1/2 m r^2) ((R-r)/r)^2 alpha'^2 = 3/4 m (R-r)^2 alpha'^2
  PE   = -m g (R - r)(cos alpha + cos beta) + 1/2 k (|A - B| - l)^2

What to look for
  KE + PE is conserved (rolling friction does no work). Compare with the sliding case:
  rolling cylinders have 3/2 the effective inertia, so everything happens a bit slower.
  Contact between the two cylinders isn't modeled; the run prints a note if they overlap.
  If the R - r vs R detail differs from your pset solution, check whether the problem
  defined R as the path of the centers.
"""
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from common import animate, cli, lagrange_eom, report

G, M, R_PIPE, R_CYL, K, L_REST = 9.81, 1.0, 2.0, 0.2, 80.0, 1.0
ALPHA0, BETA0 = 0.45, 1.35
FPS, T_END = 30, 10.0
RC = R_PIPE - R_CYL      # radius of the path of the centers


def derive():
    a, b, ad, bd = sp.symbols("a b ad bd")
    g, m, rc, k, l = sp.symbols("g m rc k l", positive=True)
    KE = sp.Rational(3, 4) * m * rc**2 * (ad**2 + bd**2)
    A = sp.Matrix([rc * sp.sin(a), -rc * sp.cos(a)])
    B = sp.Matrix([rc * sp.sin(b), -rc * sp.cos(b)])
    d = sp.sqrt((B - A).dot(B - A))
    PE = -m * g * rc * (sp.cos(a) + sp.cos(b)) + sp.Rational(1, 2) * k * (d - l) ** 2
    return lagrange_eom(KE, PE, (a, b), (ad, bd), (g, m, rc, k, l))


def energy(z):
    a, b, ad, bd = z
    d = np.hypot(RC * (np.sin(b) - np.sin(a)), RC * (np.cos(b) - np.cos(a)))
    return 0.75 * M * RC**2 * (ad**2 + bd**2) - M * G * RC * (np.cos(a) + np.cos(b)) + 0.5 * K * (d - L_REST) ** 2


def main(save=None, show=True):
    accel = derive()
    rhs = lambda t, z: np.r_[z[2:], accel(z[:2], z[2:], G, M, RC, K, L_REST)]
    t = np.linspace(0, T_END, int(T_END * FPS))
    z = solve_ivp(rhs, (0, T_END), [ALPHA0, BETA0, 0, 0], t_eval=t, rtol=1e-10, atol=1e-12).y
    print("PSET 6 cylinders in a half-pipe")
    report("KE + PE", energy(z))
    worst = np.degrees(np.abs(z[:2]).max())
    print(f"  largest angle reached {worst:.1f} deg" + ("  (past the rim! they'd fly out)" if worst > 90 else ""))
    gap = RC * np.hypot(np.sin(z[1]) - np.sin(z[0]), np.cos(z[1]) - np.cos(z[0])) - 2 * R_CYL
    if gap.min() < 0:
        print(f"  note: cylinders overlap by up to {-gap.min() * 1000:.0f} mm (contact isn't modeled)")

    fig, ax = plt.subplots(figsize=(6, 4))
    ph = np.linspace(np.pi, 2 * np.pi, 200)
    ax.plot(R_PIPE * np.cos(ph), R_PIPE * np.sin(ph), "k-", lw=2)
    ax.set_xlim(-R_PIPE * 1.1, R_PIPE * 1.1); ax.set_ylim(-R_PIPE * 1.1, 0.3); ax.set_aspect("equal")
    ax.set_title("PSET 6: rolling cylinders + spring in a half-pipe")
    cyl = [plt.Circle((0, 0), R_CYL, color=c, alpha=0.8) for c in ("tab:blue", "tab:red")]
    for c in cyl:
        ax.add_patch(c)
    spokes = [ax.plot([], [], "w-", lw=1.5)[0] for _ in range(2)]
    spring, = ax.plot([], [], "-", color="tab:green", lw=1.5)
    # spin angle = rolled arc / r (sign: rolling on the inside turns opposite to the sweep)
    spin = -(RC / R_CYL) * z[:2]

    def update(i):
        cs = []
        for n in range(2):
            c = RC * np.array([np.sin(z[n, i]), -np.cos(z[n, i])])
            cyl[n].center = c; cs.append(c)
            s = spin[n, i]
            spokes[n].set_data([c[0], c[0] + R_CYL * np.sin(s)], [c[1], c[1] - R_CYL * np.cos(s)])
        spring.set_data([cs[0][0], cs[1][0]], [cs[0][1], cs[1][1]])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
