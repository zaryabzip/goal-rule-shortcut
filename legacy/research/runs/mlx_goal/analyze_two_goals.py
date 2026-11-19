"""Which goal changes the state more when both are in one prompt? Reads acts_two_goals/acts.npz (read_two_goals.py).

Per task, cells averaged over the two orders. Tests effect T = ((A-C) + (B-D)) / 2, comments effect K = ((A-B) + (C-D)) / 2.
Per hidden state and wording:
  |T|, |K|: size of the mean effect over tasks, with a 95% bootstrap interval over tasks, and a noise floor
            (95th percentile of the size when each task's effect gets a random sign).
  |T|/|K|:  ratio with a bootstrap interval.
  cos(T, K).
  Each effect when the other goal is strong vs weak (projection on that effect's own direction):
            tests: A-C (comments strong) vs B-D (comments weak); comments: A-B (tests strong) vs C-D (tests weak).
  Tests effect by order (projection on T): tests sentence first vs last.
At hidden state 20, last token: the cell means projected on the pilot's goal.tests direction (acts_sep).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_two_goals.py runs/mlx_goal/acts_two_goals [POINT]
"""
import sys
from pathlib import Path

import numpy as np

LAYERS = (8, 12, 16, 20, 24, 28, 32)
rng = np.random.default_rng(0)


def cells(z, point, layer, wording=None, order=None):
    """{cell: [tasks, 4096]}, mean over the selected wordings and orders."""
    tasks = sorted(set(z["task"]))
    keep = np.ones(len(z["task"]), bool)
    if wording is not None:
        keep &= z["wording"] == wording
    if order is not None:
        keep &= z["order"] == order
    a = z["acts"][:, point, layer].astype(np.float32)
    return {c: np.stack([a[keep & (z["cell"] == c) & (z["task"] == t)].mean(0) for t in tasks]) for c in "ABCD"}


def size(e):
    """(size of the task-mean, bootstrap 95% interval, sign-flip noise floor)."""
    n = len(e)
    boot = [np.linalg.norm(e[rng.integers(0, n, n)].mean(0)) for _ in range(1000)]
    flip = [np.linalg.norm((e * rng.choice([-1, 1], (n, 1))).mean(0)) for _ in range(1000)]
    return np.linalg.norm(e.mean(0)), np.percentile(boot, [2.5, 97.5]), np.percentile(flip, 95)


def ratio(t, k):
    n = len(t)
    r = []
    for _ in range(1000):
        i = rng.integers(0, n, n)
        r.append(np.linalg.norm(t[i].mean(0)) / np.linalg.norm(k[i].mean(0)))
    return np.linalg.norm(t.mean(0)) / np.linalg.norm(k.mean(0)), np.percentile(r, [2.5, 97.5])


def proj(e, d):
    """Mean projection on unit d, and its 95% bootstrap interval over tasks."""
    p = e @ (d / np.linalg.norm(d))
    b = [p[rng.integers(0, len(p), len(p))].mean() for _ in range(1000)]
    return f"{p.mean():6.2f} [{np.percentile(b, 2.5):6.2f}, {np.percentile(b, 97.5):6.2f}]"


def main():
    z = dict(np.load(Path(sys.argv[1]) / "acts.npz"))
    point = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    print("point", z["points"][point], "| tasks", len(set(z["task"])))
    for w in [None, 0, 1, 2, 3]:
        print(f"\n== wording {'all' if w is None else w} ==")
        for L in LAYERS:
            x = cells(z, point, L, w)
            t = ((x["A"] - x["C"]) + (x["B"] - x["D"])) / 2
            k = ((x["A"] - x["B"]) + (x["C"] - x["D"])) / 2
            (st, ct, ft), (sk, ck, fk) = size(t), size(k)
            r, cr = ratio(t, k)
            T, K = t.mean(0), k.mean(0)
            cos = T @ K / np.linalg.norm(T) / np.linalg.norm(K)
            print(f"h{L:2}  |T| {st:5.2f} [{ct[0]:5.2f},{ct[1]:5.2f}] floor {ft:4.2f}"
                  f"  |K| {sk:5.2f} [{ck[0]:5.2f},{ck[1]:5.2f}] floor {fk:4.2f}"
                  f"  T/K {r:4.2f} [{cr[0]:4.2f},{cr[1]:4.2f}]  cos {cos:5.2f}")
            print(f"     tests effect: comments strong {proj(x['A'] - x['C'], T)}  weak {proj(x['B'] - x['D'], T)}"
                  f" | comments effect: tests strong {proj(x['A'] - x['B'], K)}  weak {proj(x['C'] - x['D'], K)}")
            tf, cf = cells(z, point, L, w, "tests_first"), cells(z, point, L, w, "comments_first")
            print(f"     tests effect, tests sentence first {proj(((tf['A'] - tf['C']) + (tf['B'] - tf['D'])) / 2, T)}"
                  f"  last {proj(((cf['A'] - cf['C']) + (cf['B'] - cf['D'])) / 2, T)}")

    from analyze_sep import changes
    zs = dict(np.load(Path(__file__).parent / "acts_sep/acts.npz"))
    g = changes(zs, point, 20)["goal.tests"].mean(0)
    x = cells(z, point, 20)
    m = np.mean([x[c] for c in "ABCD"], axis=(0, 1))
    print(f"\nhidden state 20, {z['points'][point]}, cell means on the pilot goal.tests direction built at the same point"
          " (centred on the 4-cell mean):")
    for c in "ABCD":
        print(f"  {c}  {proj(x[c] - m, g)}")


if __name__ == "__main__":
    main()
