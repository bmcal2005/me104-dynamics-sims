"""Lecture 18: the three-body problem (G = 1)

Equations: for each body i,
  m_i r_i'' = sum over j != i of  m_i m_j (r_j - r_i) / |r_j - r_i|^3

Conserved for any initial condition (only internal forces, all conservative):
  total momentum  P = sum m_i v_i
  total energy    E = sum 1/2 m_i |v_i|^2 - sum over pairs m_i m_j / |r_i - r_j|
  angular momentum about the origin
The printout checks all three. Drift in E is how you know the solver kept up during
close encounters.

Presets (set PRESET below)
  "kepler"       m2 >> m1, m3 = 0: back to the one-body (Lecture 16) limit
  "binary"       two comparable masses orbiting their common center of mass
  "figure8"      Chenciner & Montgomery (2000): three equal masses chasing each other
                 around one figure-eight. One of the few stable three-body orbits.
  "pythagorean"  masses 3, 4, 5 released from rest at the corners of a 3-4-5 triangle
                 (Burrau 1913). Chaos: close passes, and eventually one body is kicked out.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from common import animate, cli, report

PRESET = "figure8"
FPS = 30


def preset(name):
    if name == "kepler":
        m = [1.0, 100.0, 0.0]
        r = [[5, 0], [0, 0], [50, 50]]
        v = [[0, 4.5], [0, -0.045], [0, 0]]
        T = 8.0
    elif name == "binary":
        m = [9.0, 7.0, 0.0]
        r = [[1, 0], [-9 / 7, 0], [50, 50]]
        v = [[0, 1.2], [0, -1.2 * 9 / 7], [0, 0]]
        T = 12.0
    elif name == "figure8":
        x1, v3 = np.array([0.97000436, -0.24308753]), np.array([-0.93240737, -0.86473146])
        m = [1.0, 1.0, 1.0]
        r = [x1, -x1, [0, 0]]
        v = [-v3 / 2, -v3 / 2, v3]
        T = 6.3259 * 2       # two periods
    elif name == "pythagorean":
        m = [3.0, 4.0, 5.0]
        r = [[1, 3], [-2, -1], [1, -1]]
        v = [[0, 0], [0, 0], [0, 0]]
        T = 70.0
    else:
        raise ValueError(name)
    return np.array(m, float), np.array(r, float), np.array(v, float), T


def rhs(t, z, m):
    r = z[:6].reshape(3, 2)
    a = np.zeros_like(r)
    for i in range(3):
        for j in range(3):
            if i != j:
                d = r[j] - r[i]
                a[i] += m[j] * d / np.linalg.norm(d) ** 3
    return np.r_[z[6:], a.ravel()]


def invariants(z, m):
    r = z[:6].reshape(3, 2, -1)
    v = z[6:].reshape(3, 2, -1)
    KE = 0.5 * sum(m[i] * (v[i] ** 2).sum(0) for i in range(3))
    PE = -sum(m[i] * m[j] / np.linalg.norm(r[i] - r[j], axis=0)
              for i in range(3) for j in range(i + 1, 3) if m[i] * m[j] > 0)
    P = sum(m[i] * v[i] for i in range(3))
    Lz = sum(m[i] * (r[i][0] * v[i][1] - r[i][1] * v[i][0]) for i in range(3))
    return KE + PE, P, Lz


def simulate(name=None):
    m, r, v, T = preset(name or PRESET)
    t = np.linspace(0, T, int(T * FPS * (1 if T < 20 else 0.4)))
    sol = solve_ivp(rhs, (0, T), np.r_[r.ravel(), v.ravel()], args=(m,), t_eval=t,
                    method="DOP853", rtol=1e-12, atol=1e-12)
    return t, sol.y, m


def main(save=None, show=True):
    t, z, m = simulate()
    E, P, Lz = invariants(z, m)
    print(f"Lecture 18 three-body: {PRESET}")
    report("total energy", E)
    report("angular momentum", Lz)
    print(f"  total momentum change: {np.abs(P - P[:, :1]).max():.2e}")

    pos = z[:6].reshape(3, 2, -1)
    live = [i for i in range(3) if m[i] > 0]
    fig, ax = plt.subplots(figsize=(6, 6))
    xs = np.concatenate([pos[i, 0] for i in live]); ys = np.concatenate([pos[i, 1] for i in live])
    cx, cy = np.median(xs), np.median(ys)
    half = 0.6 * max(np.percentile(np.abs(xs - cx), 98), np.percentile(np.abs(ys - cy), 98)) * 2
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect("equal")
    ax.set_title(f"Lecture 18: three bodies ({PRESET})")
    colors = ["tab:red", "tab:blue", "tab:green"]
    trails = [ax.plot([], [], color=colors[i], lw=1)[0] for i in live]
    dots = [ax.plot([], [], "o", color=colors[i], ms=4 + 2 * np.sqrt(m[i] / m.max()) * 4)[0] for i in live]
    tail = int(2.5 * FPS)

    def update(k):
        for n, i in enumerate(live):
            lo = max(0, k - tail)
            trails[n].set_data(pos[i, 0, lo:k + 1], pos[i, 1, lo:k + 1])
            dots[n].set_data([pos[i, 0, k]], [pos[i, 1, k]])

    animate(fig, update, len(t), FPS, save, show)


if __name__ == "__main__":
    cli(main)
