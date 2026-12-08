"""Lecture 9: block pushed by a spring whose back end moves at constant speed (stick-slip)

Setup
  The back of the spring moves right at v0, so its position is v0 t. The block sits in
  front of it at x. Spring force on the block: Fs = k (l0 - (x - v0 t))  (pushes when compressed).
  Friction coefficients mu_s (static) > mu_k (kinetic).

Three friction cases (same logic as lecture):
  stuck (x' = 0) and |Fs| <= mu_s m g   ->  friction cancels Fs exactly, block stays put
  stuck and |Fs| > mu_s m g             ->  block breaks free and starts sliding
  sliding (x' != 0)                     ->  m x'' = Fs - mu_k m g sign(x')

Instead of testing "is the speed smaller than a tolerance" every step, this version switches
modes with events: while stuck it waits for |Fs| to hit mu_s m g, while sliding it waits for
x' to hit 0, then decides whether the block re-sticks.

What to look for
  A sawtooth: the spring loads up, the block lurches forward faster than v0, overshoots,
  stops, and sticks again (the physics behind squeaky doors and earthquakes). Raise K and
  the jumps get smaller and more frequent; with MU_S = MU_K the block slides smoothly.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli

M, G, MU_S, MU_K = 1.0, 9.81, 0.4, 0.2
K, L0, V0 = 500.0, 0.01, 0.05
T_END = 10 * L0 / V0          # long enough for the spring end to travel 10 rest lengths
FPS = 30


def spring(t, x):
    return K * (L0 - (x - V0 * t))


def simulate():
    ts, xs, vs = [np.array([0.0])], [np.array([L0])], [np.array([0.0])]
    t0, x0, stuck = 0.0, L0, True
    while t0 < T_END - 1e-9:
        if stuck:
            # x stays at x0; solve |Fs| = mu_s m g for the release time (Fs grows linearly here)
            Fs0 = spring(t0, x0)
            t_rel = t0 + (MU_S * M * G - Fs0) / (K * V0)
            t_rel = min(max(t_rel, t0), T_END)
            seg = np.linspace(t0, t_rel, 50)[1:]
            ts.append(seg); xs.append(np.full_like(seg, x0)); vs.append(np.zeros_like(seg))
            t0, stuck = t_rel, False
            if t0 >= T_END:
                break
            direction = np.sign(spring(t0, x0))
        else:
            def rhs(t, z, d=direction):
                return [z[1], (spring(t, z[0]) - MU_K * M * G * d) / M]

            stop = lambda t, z: z[1]
            stop.terminal, stop.direction = True, -direction
            sol = solve_ivp(rhs, (t0, T_END), [x0, 1e-12 * direction], events=stop,
                            max_step=1e-3, rtol=1e-10, atol=1e-12)
            ts.append(sol.t[1:]); xs.append(sol.y[0, 1:]); vs.append(sol.y[1, 1:])
            t0, x0 = sol.t[-1], sol.y[0, -1]
            if abs(spring(t0, x0)) <= MU_S * M * G:
                stuck = True
            else:
                direction = np.sign(spring(t0, x0))
    return np.concatenate(ts), np.concatenate(xs), np.concatenate(vs)


def main(save=None, show=True):
    t, x, v = simulate()
    slips = np.sum(np.diff((v > 0).astype(int)) == 1)
    print("Lecture 9 stick-slip block")
    print(f"  {slips} slip events, peak block speed {v.max():.3f} m/s vs spring end speed {V0} m/s")

    tf = np.linspace(0, t[-1], int(t[-1] * FPS * 3))  # 3x slow motion
    xf, vf = np.interp(tf, t, x), np.interp(tf, t, v)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 5.5), gridspec_kw={"height_ratios": [1, 2]})
    ax.set_xlim(0, 11 * L0); ax.set_ylim(-0.01, 0.01); ax.set_yticks([])
    ax.axhline(-0.004, color="k"); ax.set_title("Lecture 9: stick-slip")
    back, = ax.plot([], [], "kx", ms=12, mew=3)
    spr, = ax.plot([], [], "-", color="tab:green", lw=3)
    box, = ax.plot([], [], "s", ms=22, color="tab:blue")
    ax2.plot(t, v, color="tab:blue", label="block speed")
    ax2.axhline(V0, color="k", ls="--", label="spring end speed v0")
    ax2.set_xlabel("t (s)"); ax2.set_ylabel("v (m/s)"); ax2.legend(fontsize=8)
    dot, = ax2.plot([], [], "o", color="tab:blue")

    def update(i):
        b = V0 * tf[i]
        back.set_data([b], [0]); spr.set_data([b, xf[i]], [0, 0]); box.set_data([xf[i]], [0])
        dot.set_data([tf[i]], [vf[i]])

    fig.tight_layout()
    animate(fig, update, len(tf), FPS, save, show)


if __name__ == "__main__":
    cli(main)
