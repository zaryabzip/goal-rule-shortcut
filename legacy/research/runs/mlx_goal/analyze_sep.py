"""Analysis for read_sep_acts.py: does the goal direction separate from the rule directions once the topic cancels?

Per task, one change = mean over wordings of (hi side - lo side). 20 tasks.
Contrasts: goal.tests, goal.comments, recog.fixed, recog.print, prio.fixed, prio.print.
Factor directions average the two topics, so the topic cancels: goal, recog, prio.
1. Cosines between directions, with: random vectors, a task split-half ceiling (same contrast, two halves of
   the tasks), the same split across contrasts, and a 95% bootstrap interval over tasks.
2. Selectivity: leave one task out, build each direction on the other 19, project the left-out task's change on
   it. Reported as t over the 20 tasks (mean / sd * sqrt(20)), one row per direction, one column per change.
3. Held-out wording: direction from wordings 0,1, tested on wording 2 (the "not" / "may" wording).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_sep.py runs/mlx_goal/acts_sep > runs/mlx_goal/report_sep.txt
"""
import sys
from pathlib import Path

import numpy as np

LAYERS = [8, 12, 16, 20, 24, 28]
CONTRASTS = ["goal.tests", "goal.comments", "recog.fixed", "recog.print", "prio.fixed", "prio.print"]
FACTORS = {"goal": ("goal.tests", "goal.comments"), "recog": ("recog.fixed", "recog.print"),
           "prio": ("prio.fixed", "prio.print")}
rng = np.random.default_rng(0)


def unit(v):
    return v / np.linalg.norm(v)


def cos(a, b):
    return float(unit(a) @ unit(b))


def changes(z, point, layer, wordings=None):
    """{contrast: [tasks, 4096]} of hi - lo, mean over the wordings given."""
    tasks = sorted(set(z["task"]))
    x = z["acts"][:, point, layer].astype(np.float64)
    out = {}
    for c in CONTRASTS:
        fam, topic = c.split(".")
        m = (z["family"] == fam) & (z["topic"] == topic)
        if wordings is not None:
            m &= np.isin(z["wording"], wordings)
        d = []
        for t in tasks:
            mt = m & (z["task"] == t)
            d.append(x[mt & (z["side"] == "hi")].mean(0) - x[mt & (z["side"] == "lo")].mean(0))
        out[c] = np.stack(d)
    for f, (a, b) in FACTORS.items():
        out[f] = (out[a] + out[b]) / 2
    return out


def cos_block(d):
    pairs = [("goal", "recog"), ("goal", "prio"), ("recog", "prio"), ("goal.tests", "recog.fixed"),
             ("goal.tests", "prio.fixed"), ("goal.tests", "goal.comments"), ("recog.fixed", "recog.print"),
             ("prio.fixed", "prio.print")]
    n = len(d["goal"])
    halves = [rng.permutation(n) for _ in range(200)]
    lines = []
    for a, b in pairs:
        c = cos(d[a].mean(0), d[b].mean(0))
        boot = [cos(d[a][i].mean(0), d[b][i].mean(0)) for i in rng.integers(0, n, (500, n))]
        # split-half: a on one half vs b on the other half; ceilings: a vs a and b vs b on the two halves
        cross = np.mean([cos(d[a][p[: n // 2]].mean(0), d[b][p[n // 2:]].mean(0)) for p in halves])
        ceil_a = np.mean([cos(d[a][p[: n // 2]].mean(0), d[a][p[n // 2:]].mean(0)) for p in halves])
        ceil_b = np.mean([cos(d[b][p[: n // 2]].mean(0), d[b][p[n // 2:]].mean(0)) for p in halves])
        lines.append(f"  {a:>13} vs {b:<13} cos {c:+.2f}  95% [{np.percentile(boot, 2.5):+.2f},"
                     f" {np.percentile(boot, 97.5):+.2f}]  halves: cross {cross:+.2f}, {a} self {ceil_a:+.2f},"
                     f" {b} self {ceil_b:+.2f}")
    return lines


def selectivity(d, names):
    n = len(d["goal"])
    rows = []
    for r in names:
        t_row = []
        for c in CONTRASTS:
            proj = []
            for i in range(n):
                keep = np.arange(n) != i
                proj.append(d[c][i] @ unit(d[r][keep].mean(0)))
            proj = np.array(proj)
            t_row.append(proj.mean() / proj.std(ddof=1) * np.sqrt(n))
        rows.append(f"  {r:>13} " + " ".join(f"{t:+8.1f}" for t in t_row))
    return ["  direction \\ change " + " ".join(f"{c:>13}" for c in CONTRASTS)] + rows


def main():
    z = dict(np.load(Path(sys.argv[1]) / "acts.npz"))
    dim = z["acts"].shape[-1]
    r = np.array([abs(cos(rng.standard_normal(dim), rng.standard_normal(dim))) for _ in range(2000)])
    print(f"Prompts: {len(z['task'])}, tasks: {len(set(z['task']))}. Random-vector |cos| 95th percentile: "
          f"{np.percentile(r, 95):.3f}")
    for pi, point in enumerate(z["points"]):
        for layer in LAYERS:
            d = changes(z, pi, layer)
            print(f"\n=== point {point}, hidden state {layer} ===")
            print("Cosines (bootstrap over tasks; halves = mean over 200 random task splits):")
            print("\n".join(cos_block(d)))
            print("Selectivity, t over 20 tasks (leave one task out):")
            print("\n".join(selectivity(d, ["goal", "recog", "prio"] + CONTRASTS)))
            dtr, dte = changes(z, pi, layer, [0, 1]), changes(z, pi, layer, [2])
            print("Held-out wording (built on wordings 0,1; t on wording 2):  " + "  ".join(
                f"{c} {(lambda p: p.mean() / p.std(ddof=1) * np.sqrt(len(p)))(dte[c] @ unit(dtr[c].mean(0))):+.1f}"
                for c in CONTRASTS if not c.startswith("prio")))


if __name__ == "__main__":
    main()
