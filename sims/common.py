"""Shared helpers for the ME104 simulations.

Every sim script exposes main(save=None, show=True):
    python sims/l40_double_pendulum.py              -> opens an animation window
    python sims/l40_double_pendulum.py --save x.gif -> writes a GIF (or .mp4 if ffmpeg is installed)
"""
import argparse

import matplotlib
import numpy as np


def cli(main):
    """Standard command line for every sim."""
    p = argparse.ArgumentParser()
    p.add_argument("--save", help="write the animation to a .gif or .mp4 instead of only showing it")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    a = p.parse_args()
    if a.no_show:
        matplotlib.use("Agg")
    main(save=a.save, show=not a.no_show)


def animate(fig, update, n_frames, fps=30, save=None, show=True):
    """Run update(i) for i in range(n_frames); save and/or show the result."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

    if not save and not show:
        update(n_frames - 1)   # still exercise the drawing code once
        plt.close(fig)
        return None
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
    if save:
        writer = FFMpegWriter(fps=fps) if save.endswith(".mp4") else PillowWriter(fps=fps)
        anim.save(save, writer=writer, dpi=80)
        print(f"saved {save}")
    if show:
        plt.show()
    plt.close(fig)
    return anim


def report(name, series):
    """Print how much a quantity that should stay constant actually drifted."""
    series = np.asarray(series, dtype=float)
    change = np.max(np.abs(series - series[0]))
    if abs(series[0]) < 1e-9:      # starts at zero: relative drift means nothing
        print(f"  {name:<28s} start  0   max absolute change {change:.2e}")
        return change
    drift = change / abs(series[0])
    print(f"  {name:<28s} start {series[0]: .6g}   max relative drift {drift:.2e}")
    return drift


def lagrange_eom(KE, PE, q, qd, extra_symbols=()):
    """Euler-Lagrange equations, solved for the accelerations.

    KE, PE: sympy expressions in q, qd (and any parameters in extra_symbols)
    Returns f(q_values, qd_values, *param_values) -> numpy array of qdd.

    d/dt(dL/dqd) - dL/dq = 0 is linear in qdd, so write it as M(q) qdd = b(q, qd)
    and solve that linear system numerically at each step.
    """
    import sympy as sp

    L = KE - PE
    n = len(q)
    qdd = sp.symbols(f"qdd0:{n}")
    t = sp.Symbol("t")
    # make q, qd functions of time so we can take d/dt, then swap back
    qf = [sp.Function(f"q{i}")(t) for i in range(n)]
    to_t = {**{q[i]: qf[i] for i in range(n)}, **{qd[i]: qf[i].diff(t) for i in range(n)}}
    eqs = []
    for i in range(n):
        dL_dqd = sp.diff(L, qd[i]).subs(to_t)
        dL_dq = sp.diff(L, q[i]).subs(to_t)
        e = sp.diff(dL_dqd, t) - dL_dq
        back = {}
        for j in range(n):
            back[qf[j].diff(t, 2)] = qdd[j]
        for j in range(n):
            back[qf[j].diff(t)] = qd[j]
        for j in range(n):
            back[qf[j]] = q[j]
        eqs.append(sp.expand(e.subs(back)))
    M, b = sp.linear_eq_to_matrix(eqs, qdd)
    args = (*q, *qd, *extra_symbols)
    M_f = sp.lambdify(args, M, "numpy")
    b_f = sp.lambdify(args, b, "numpy")

    def f(qv, qdv, *params):
        a = (*qv, *qdv, *params)
        return np.linalg.solve(np.array(M_f(*a), dtype=float), np.array(b_f(*a), dtype=float).ravel())

    return f
