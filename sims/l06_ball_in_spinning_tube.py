"""Lecture 6: ball in a tube spinning at constant rate, with drag (polar coordinates)

Setup
  A straight tube spins in a horizontal plane about one end at constant omega.
  A ball of mass m starts at r = l0, at rest relative to the tube. Air drag inside
  the tube resists sliding: F_drag = -c r' e_r.  The wall pushes with N e_theta.

Polar acceleration:  a = (r'' - r th'^2) e_r + (r th'' + 2 r' th') e_theta,  th' = omega, th'' = 0

  e_r:      m (r'' - r omega^2) = -c r'    ->   r'' + (c/m) r' - omega^2 r = 0
  e_theta:  m (2 r' omega)       = N        ->   the wall force is pure Coriolis

Closed form: roots b1,2 = -c/2m -/+ sqrt(c^2/4m^2 + omega^2), and with r(0)=l0, r'(0)=0
  r(t) = l0 / (b2 - b1) * (b2 e^{b1 t} - b1 e^{b2 t})

What to look for
  b2 > 0 always, so the ball always flies out; drag only slows it. N grows with r',
  so the tube wall works harder the faster the ball slides. The plot compares the
  closed form with a numerical solve of the same ODE.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli

M, OMEGA, C, L0, TUBE = 1.0, 2.0, 0.5, 0.2, 3.0
FPS = 30


def simulate():
    b1 = -C / (2 * M) - np.sqrt(C**2 / (4 * M**2) + OMEGA**2)
    b2 = -C / (2 * M) + np.sqrt(C**2 / (4 * M**2) + OMEGA**2)
    exit_ev = lambda t, y: y[0] - TUBE
    exit_ev.terminal = True
    sol = solve_ivp(lambda t, y: [y[1], OMEGA**2 * y[0] - C / M * y[1]],
                    (0, 20), [L0, 0.0], events=exit_ev, dense_output=True, rtol=1e-10, atol=1e-12)
    t = np.linspace(0, sol.t[-1], max(int(sol.t[-1] * FPS), 2))
    r_num, rd_num = sol.sol(t)
    r_exact = L0 / (b2 - b1) * (b2 * np.exp(b1 * t) - b1 * np.exp(b2 * t))
    N = 2 * M * rd_num * OMEGA
    return t, r_num, r_exact, N


def main(save=None, show=True):
    t, r, r_exact, N = simulate()
    print("Lecture 6 ball in spinning tube")
    print(f"  ball leaves the tube at t = {t[-1]:.3f} s")
    print(f"  max |r_numerical - r_closed_form| = {np.max(np.abs(r - r_exact)):.2e} m")

    th = OMEGA * t
    fig = plt.figure(figsize=(9, 4.5))
    ax = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 4)
    lim = TUBE * 1.15
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title("Lecture 6: ball in a spinning tube")
    ax.plot(0, 0, "ko")
    tube, = ax.plot([], [], color="0.6", lw=8, solid_capstyle="butt", alpha=0.6)
    ball, = ax.plot([], [], "o", color="tab:red", ms=10)
    trail, = ax.plot([], [], ":", color="tab:red")
    ax2.plot(t, r_exact, "k-", label="closed form")
    ax2.plot(t[::4], r[::4], "o", ms=3, color="tab:red", label="numerical")
    ax2.set_ylabel("r (m)"); ax2.legend(fontsize=8)
    ax3.plot(t, N, color="tab:purple"); ax3.set_ylabel("wall force N (N)"); ax3.set_xlabel("t (s)")
    m2, = ax2.plot([], [], "o", color="tab:red")
    m3, = ax3.plot([], [], "o", color="tab:purple")

    def update(i):
        tube.set_data([0, TUBE * np.cos(th[i])], [0, TUBE * np.sin(th[i])])
        ball.set_data([r[i] * np.cos(th[i])], [r[i] * np.sin(th[i])])
        trail.set_data(r[:i + 1] * np.cos(th[:i + 1]), r[:i + 1] * np.sin(th[:i + 1]))
        m2.set_data([t[i]], [r[i]]); m3.set_data([t[i]], [N[i]])

    fig.tight_layout()
    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
