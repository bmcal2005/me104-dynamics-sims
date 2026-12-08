"""Lecture 28: two rolling wheels linked by a rigid bar (rigid-body kinematics)

Setup
  Wheel 1 (radius R1) and wheel 2 (radius R2) roll without slipping on flat ground.
  A rigid bar of length L_bar is pinned to each wheel at half its radius (points A, B).
  Wheel 1 is driven: th1'' = alpha1 (constant), th1'(0) = w1_0. Angles are clockwise,
  so the wheels roll to the right.

Kinematics
  Rolling:   x_C = x_C0 + R th            (center moves R per radian)
  Pins:      A = C1 + (R1/2)(sin th1, cos th1),   B = C2 + (R2/2)(sin th2, cos th2)
  Rigid bar: |B - A| = L_bar                -> solved for th2 at every instant (Newton's method)

Velocity analysis (what you'd do by hand)
  Each pin's velocity comes from rolling (instant center at the ground contact point).
  The bar can't stretch, so A and B have the same velocity component along the bar:
      (B - A) . v_B = (B - A) . v_A
  With v_A = w1 dA/dth1 and v_B = w2 dB/dth2, this is one linear equation for w2:
      w2 = w1 [(B - A) . dA/dth1] / [(B - A) . dB/dth2]

What to look for
  The bottom plot compares that formula for w2 with a numerical derivative of the solved
  th2(t): they lie on top of each other. The bar length stays constant (printed). Wheel 2
  doesn't turn at a steady rate: it surges and lags as the bar's angle changes each lap.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import animate, cli

R1, R2, D0 = 1.0, 1.5, 4.0
W1_0, ALPHA1 = 1.5, 0.2
FPS, T_END = 30, 6.0


def pin(theta, R, xc0):
    c = np.array([xc0 + R * theta, R])
    return c + (R / 2) * np.array([np.sin(theta), np.cos(theta)]), c


def dpin(theta, R):
    return np.array([R, 0.0]) + (R / 2) * np.array([np.cos(theta), -np.sin(theta)])


def simulate():
    t = np.linspace(0, T_END, int(T_END * FPS))
    th1 = W1_0 * t + 0.5 * ALPHA1 * t**2
    w1 = W1_0 + ALPHA1 * t
    L_bar = np.linalg.norm(pin(0, R2, D0)[0] - pin(0, R1, 0)[0])
    th2, w2 = np.zeros_like(t), np.zeros_like(t)
    guess = 0.0
    for i in range(len(t)):
        A, _ = pin(th1[i], R1, 0.0)
        for _ in range(50):                          # Newton on f = |B - A|^2 - L^2
            B, _ = pin(guess, R2, D0)
            f = (B - A) @ (B - A) - L_bar**2
            df = 2 * (B - A) @ dpin(guess, R2)
            step = f / df
            guess -= step
            if abs(step) < 1e-13:
                break
        th2[i] = guess
        B, _ = pin(guess, R2, D0)
        w2[i] = w1[i] * ((B - A) @ dpin(th1[i], R1)) / ((B - A) @ dpin(guess, R2))
        guess += w2[i] * (t[1] - t[0])               # predict the next angle
    return t, th1, th2, w1, w2, L_bar


def main(save=None, show=True):
    t, th1, th2, w1, w2, L_bar = simulate()
    lengths = [np.linalg.norm(pin(b, R2, D0)[0] - pin(a, R1, 0)[0]) for a, b in zip(th1, th2)]
    w2_num = np.gradient(th2, t, edge_order=2)
    print("Lecture 28 wheels + coupling bar")
    print(f"  bar length: {L_bar:.6f}, max error {np.max(np.abs(np.array(lengths) - L_bar)):.2e}")
    print(f"  max |w2 formula - w2 numerical| = {np.max(np.abs(w2 - w2_num)[2:-2]):.2e} rad/s")

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 6), gridspec_kw={"height_ratios": [1.3, 1]})
    ax.set_aspect("equal"); ax.set_ylim(-0.3, 3.4)
    ax.set_title("Lecture 28: rolling wheels + rigid bar")
    ground, = ax.plot([], [], "k-", lw=2)
    w_1 = plt.Circle((0, 0), R1, fill=False, lw=2, color="tab:blue")
    w_2 = plt.Circle((0, 0), R2, fill=False, lw=2, color="tab:red")
    ax.add_patch(w_1); ax.add_patch(w_2)
    spokes = [ax.plot([], [], color=c, lw=1)[0] for c in ("tab:blue", "tab:red")]
    bar, = ax.plot([], [], "k-o", lw=3, ms=5)
    ax2.plot(t, w1, "tab:blue", label="w1 (driven)")
    ax2.plot(t, w2, "tab:red", label="w2 from velocity analysis")
    ax2.plot(t[::6], w2_num[::6], "k.", label="w2 numerical d(th2)/dt")
    ax2.set_xlabel("t (s)"); ax2.set_ylabel("rad/s"); ax2.legend(fontsize=8)
    dot, = ax2.plot([], [], "ko")

    def update(i):
        A, C1 = pin(th1[i], R1, 0.0)
        B, C2 = pin(th2[i], R2, D0)
        w_1.center, w_2.center = C1, C2
        for s, c, R, th in ((spokes[0], C1, R1, th1[i]), (spokes[1], C2, R2, th2[i])):
            s.set_data([c[0] - R * np.sin(th), c[0] + R * np.sin(th)],
                       [c[1] - R * np.cos(th), c[1] + R * np.cos(th)])
        bar.set_data([A[0], B[0]], [A[1], B[1]])
        mid = (C1[0] + C2[0]) / 2
        ax.set_xlim(mid - 5, mid + 5)
        ground.set_data([mid - 6, mid + 6], [0, 0])
        dot.set_data([t[i]], [w2[i]])

    fig.tight_layout()
    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
