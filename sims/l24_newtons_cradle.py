"""Lecture 24: Newton's cradle (impacts, coefficient of restitution)

Setup
  Five equal pendulums (mass m, string L), hung so the balls just touch at rest.
  Between impacts each one is a simple pendulum:  th'' = -(g/L) sin th

Impact between neighbors (equal masses, line of impact horizontal, near the bottom)
  momentum:     m v1 + m v2 = m v1' + m v2'
  restitution:  v2' - v1' = -e (v2 - v1)
  ->  v1' = ((1-e) v1 + (1+e) v2)/2,    v2' = ((1+e) v1 + (1-e) v2)/2
  With e = 1 the two balls just swap velocities.

Model: impacts are treated as a quick chain of two-ball collisions, resolved pass by pass
until nobody is approaching anyone. That's the assumption that produces the famous
"one in, one out". With 3+ balls, momentum + energy are two equations for more than two
unknown final speeds, so they can't pick the outcome by themselves; the answer comes from
how the impulse travels down the chain.

What to look for
  SCENARIO = 1, 2, 3 balls pulled back -> the same number fly out the other side.
  Set E below 1 (try 0.9) and watch the swing die out and the balls start moving together.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import animate, cli, report

N_BALLS, SCENARIO, E = 5, 2, 1.0   # SCENARIO = how many balls are pulled back
R, L, G, M = 0.4, 3.0, 9.81, 1.0
PULL_BACK = np.radians(-35)
DT, T_END, FPS = 2e-4, 6.0, 30


def simulate():
    pivots = np.arange(N_BALLS) * 2 * R
    th = np.zeros(N_BALLS)
    th[:SCENARIO] = PULL_BACK
    w = np.zeros(N_BALLS)
    n_steps = int(T_END / DT)
    every = int(1 / (FPS * DT))
    out_t, out_th, energy = [], [], []
    for k in range(n_steps):
        w += -(G / L) * np.sin(th) * DT          # symplectic Euler: update speed, then angle
        th += w * DT
        for _ in range(4 * N_BALLS):             # resolve the collision chain
            hit = False
            x = pivots + L * np.sin(th)
            v = L * w * np.cos(th)
            for i in range(N_BALLS - 1):
                if x[i + 1] - x[i] <= 2 * R and v[i] > v[i + 1]:
                    v1, v2 = v[i], v[i + 1]
                    v[i] = ((1 - E) * v1 + (1 + E) * v2) / 2
                    v[i + 1] = ((1 + E) * v1 + (1 - E) * v2) / 2
                    hit = True
            w = v / (L * np.cos(th))
            if not hit:
                break
        if k % every == 0:
            out_t.append(k * DT)
            out_th.append(th.copy())
            energy.append(np.sum(0.5 * M * (L * w) ** 2 + M * G * L * (1 - np.cos(th))))
    return np.array(out_t), np.array(out_th), np.array(energy), pivots


def main(save=None, show=True):
    t, th, energy, pivots = simulate()
    print(f"Lecture 24 Newton's cradle: {SCENARIO} ball(s) released, e = {E}")
    report("total KE + PE", energy)
    # how many balls are out on the far side at the first right-hand peak
    first = np.argmax(th[:, -1])
    print(f"  balls out on the right at first peak: {(th[first] > np.radians(5)).sum()}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_xlim(-2.5, pivots[-1] + 2.5); ax.set_ylim(-L - 1, 0.5); ax.set_aspect("equal")
    ax.plot([pivots[0] - 1, pivots[-1] + 1], [0, 0], "k-", lw=3)
    ax.set_title(f"Lecture 24: Newton's cradle (e = {E})")
    strings = [ax.plot([], [], "k-", lw=1)[0] for _ in range(N_BALLS)]
    balls = [plt.Circle((0, 0), R, color=plt.cm.viridis(i / N_BALLS)) for i in range(N_BALLS)]
    for b in balls:
        ax.add_patch(b)

    def update(k):
        for i in range(N_BALLS):
            bx = pivots[i] + L * np.sin(th[k, i])
            by = -L * np.cos(th[k, i])
            strings[i].set_data([pivots[i], bx], [0, by])
            balls[i].center = (bx, by)

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
