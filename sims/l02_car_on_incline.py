"""Lecture 2: car pulled up an incline by a rope over a pulley (constraint kinematics)

Setup
  Incline at angle th through the origin, unit vector along it e = (cos th, sin th).
  Car position C = s e. A fixed pulley P sits above the slope. The rope runs
  car -> pulley -> your hand, and you pull the free end in at constant speed v.

Constraint
  The car-to-pulley segment has length l1 = |P - s e|, and l1(t) = l1(0) - v t.
  Square it:  s^2 - 2 s (P.e) + |P|^2 - l1^2 = 0
           -> s(t) = P.e - sqrt((P.e)^2 - |P|^2 + l1(t)^2)    (root below the pulley)

Velocity (differentiate l1^2 = |P - s e|^2)
  2 l1 l1' = -2 (P - s e).e s'   ->   s' = v l1 / ((P - s e).e) = v / cos(psi)
  where psi is the angle between the rope and the slope.

What to look for
  The car always moves FASTER than the rope (1/cos psi >= 1), and the speed blows up
  as the car gets under the pulley and psi -> 90 deg. The bottom plot checks the
  closed form s' against a numerical derivative of s(t).
"""
import matplotlib.pyplot as plt
import numpy as np

from common import animate, cli

TH = np.radians(20)        # incline angle
P = np.array([10.0, 10.0 * np.tan(TH) + 2.0])   # pulley, 2 m above the slope
V = 1.0                    # rope pull-in speed (m/s)
S0 = 1.0                   # car starts 1 m up the slope
FPS = 30


def simulate():
    e = np.array([np.cos(TH), np.sin(TH)])
    l1_0 = np.linalg.norm(P - S0 * e)
    pe = P @ e
    # stop when the rope is 80 deg off the slope (speed is ~6x the rope speed there)
    t = np.linspace(0, l1_0 / V, 2000)
    l1 = l1_0 - V * t
    disc = pe**2 - P @ P + l1**2          # < 0 once the rope is shorter than the pulley height
    ok = disc >= 0
    t, l1, disc = t[ok], l1[ok], disc[ok]
    s = pe - np.sqrt(disc)
    rope = P[None, :] - s[:, None] * e[None, :]
    cos_psi = (rope @ e) / l1
    keep = cos_psi > np.cos(np.radians(80))
    t, l1, s, cos_psi = t[keep], l1[keep], s[keep], cos_psi[keep]
    sdot = V / cos_psi
    return t, s, sdot, e


def main(save=None, show=True):
    t, s, sdot, e = simulate()
    sdot_num = np.gradient(s, t)
    err = np.max(np.abs(sdot_num[2:-2] - sdot[2:-2]))
    print("Lecture 2 car on incline")
    print(f"  max |s'(closed form) - s'(numerical)| = {err:.2e} m/s  (finite-difference error)")

    idx = np.linspace(0, len(t) - 1, int(t[-1] * FPS)).astype(int)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 7), gridspec_kw={"height_ratios": [2, 1]})
    xs = np.linspace(-1, 12, 2)
    ax.plot(xs, xs * np.tan(TH), "k-", lw=2)
    ax.fill_between(xs, xs * np.tan(TH), -1, color="0.85")
    ax.plot(*P, "o", ms=12, color="0.4")
    ax.set_aspect("equal"); ax.set_xlim(-1, 12); ax.set_ylim(-1, 7)
    ax.set_title("Lecture 2: pulling a car up an incline")
    car, = ax.plot([], [], "s", ms=16, color="tab:blue")
    rope1, = ax.plot([], [], "r-", lw=1.5)
    rope2, = ax.plot([], [], "r-", lw=1.5)
    ax2.plot(t, sdot, "tab:blue", label="car speed  v / cos(psi)")
    ax2.plot(t[::40], sdot_num[::40], "k.", label="numerical ds/dt")
    ax2.axhline(V, color="r", ls="--", label="rope speed v")
    ax2.set_xlabel("t (s)"); ax2.set_ylabel("speed (m/s)"); ax2.legend(fontsize=8)
    marker, = ax2.plot([], [], "o", color="tab:blue")

    def update(k):
        i = idx[k]
        c = s[i] * e
        car.set_data([c[0]], [c[1]])
        rope1.set_data([c[0], P[0]], [c[1], P[1]])
        hand_y = max(P[1] - 1.0 - V * t[i], -0.9)   # free end pulled down past the pulley
        rope2.set_data([P[0], P[0]], [P[1], hand_y])
        marker.set_data([t[i]], [sdot[i]])
        return car, rope1, rope2, marker

    fig.tight_layout()
    animate(fig, update, len(idx), FPS, save, show)


if __name__ == "__main__":
    cli(main)
