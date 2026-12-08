"""Lecture 12: ball inside a spinning cone with kinetic friction (cylindrical coordinates)

Setup
  A cone z = r tan(beta) (opening upward, beta measured from horizontal) spins about z at Omega.
  A ball of mass m rides on the inside surface. Friction acts against the ball's velocity
  RELATIVE TO THE CONE, which is what drags it around and flings it up the wall.

Coordinates: inertial cylindrical (r, th, z), with z = r tan(beta) as the constraint.
  Unit normal (into the cone's hollow):  n = -sin(beta) e_r + cos(beta) e_z
  Relative velocity:  v_rel = r' e_r + r (th' - Omega) e_th + r' tan(beta) e_z,  u = v_rel / |v_rel|
  Friction:           F_f = -mu N u

Newton, component by component
  e_r:   m (r'' - r th'^2)      = -N sin(beta) - mu N u_r
  e_th:  m (r th'' + 2 r' th')  = -mu N u_th
  e_z:   m r'' tan(beta)        =  N cos(beta) - mu N u_z - m g

Eliminate r'' between e_r and e_z. Because u_z = u_r tan(beta) the friction terms cancel and
  N = m cos(beta) (g + r th'^2 tan(beta))
which you can plug back into the e_r and e_th equations.

What to look for
  The ball starts at rest in the ground frame, so it first slides down toward the tip while
  friction spins it up (th' reaches ~5 rad/s, nearly the cone's rate, around r = 0.45 m).
  Once r th'^2 beats g tan(beta) it climbs and spirals out, falling further behind the cone
  as r grows. Lower OMEGA (try 1.5) and it never gets enough spin: it ends up at the tip.
  Slip speed |v_rel| is printed at the end.

  Note: friction is smoothed near |v_rel| = 0 (u = v / sqrt(v^2 + eps^2)) so the solver
  doesn't chatter if the ball nearly co-rotates.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli

M, G, OMEGA, BETA, MU = 1.0, 9.81, 5.0, np.radians(30), 0.3
R0, R_RIM, EPS = 1.0, 3.0, 1e-3
FPS, T_MAX = 30, 8.0


def forces(z):
    r, rd, th, thd = z
    tb = np.tan(BETA)
    v = np.array([rd, r * (thd - OMEGA), rd * tb])
    u = v / np.sqrt(v @ v + EPS**2)
    N = M * np.cos(BETA) * (G + r * thd**2 * tb)
    return N, u, np.linalg.norm(v)


def rhs(t, z):
    r, rd, th, thd = z
    N, u, _ = forces(z)
    rdd = r * thd**2 + N / M * (-np.sin(BETA) - MU * u[0])
    thdd = (-2 * rd * thd - N / M * MU * u[1]) / r
    return [rd, rdd, thd, thdd]


def simulate():
    rim = lambda t, z: z[0] - R_RIM
    rim.terminal = True
    tip = lambda t, z: z[0] - 0.05
    tip.terminal = True
    sol = solve_ivp(rhs, (0, T_MAX), [R0, 0.0, 0.0, 0.0], events=[rim, tip],
                    dense_output=True, rtol=1e-9, atol=1e-11)
    t = np.linspace(0, sol.t[-1], max(int(sol.t[-1] * FPS * 2), 2))   # 2x slow motion
    return t, sol.sol(t)


def main(save=None, show=True):
    t, (r, rd, th, thd) = simulate()
    N_end, _, slip_end = forces([r[-1], rd[-1], th[-1], thd[-1]])
    print("Lecture 12 ball in spinning cone")
    print(f"  ended at t = {t[-1]:.2f} s, r = {r[-1]:.2f} m, ball spin rate {thd[-1]:.2f} rad/s (cone {OMEGA})")
    print(f"  normal force at end {N_end:.2f} N, slip speed {slip_end:.3f} m/s")

    tb = np.tan(BETA)
    x, y, zz = r * np.cos(th), r * np.sin(th), r * tb
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    rr, pp = np.meshgrid(np.linspace(0, R_RIM, 12), np.linspace(0, 2 * np.pi, 30))
    ax.plot_wireframe(rr * np.cos(pp), rr * np.sin(pp), rr * tb, color="0.75", lw=0.5)
    ax.set_xlim(-R_RIM, R_RIM); ax.set_ylim(-R_RIM, R_RIM); ax.set_zlim(0, R_RIM * tb)
    ax.set_title(f"Lecture 12: ball in a cone spinning at {OMEGA} rad/s")
    stripe, = ax.plot([], [], [], color="tab:green", lw=2)
    trail, = ax.plot([], [], [], color="tab:red", lw=1)
    ball, = ax.plot([], [], [], "o", color="k", ms=8)
    s = np.linspace(0, R_RIM, 20)

    def update(i):
        ang = OMEGA * t[i]       # a painted stripe on the cone, to show it spinning
        stripe.set_data_3d(s * np.cos(ang), s * np.sin(ang), s * tb)
        trail.set_data_3d(x[: i + 1], y[: i + 1], zz[: i + 1])
        ball.set_data_3d([x[i]], [y[i]], [zz[i]])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
