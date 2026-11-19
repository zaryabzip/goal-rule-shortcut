"""Overnight check 1 (no model): which hidden-state pick rule works on held-out units?
Uses the v2 activations. The v2 held-out units are used as development data here, so the next run
must use fresh held-out units.

Rules (all on build rows only):
  d        current rule: leave-one-out Cohen's d (goal, rule: one build wording out; shortcut: one task out)
  d_ratio  that d divided by the 95th percentile of |d| of 200 random directions on the same rows
  d_minus  that d minus the 95th percentile of |d| of random directions
For each rule and each switch x read point: the picked layer, the centered AUROC on the planned test
sets, the random p95 there, and the margin.
Usage: python runs/overnight_2026-10-19/pick_rules.py RUN_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rq1 import analyze as an  # noqa: E402

run = sys.argv[1]
OUT = Path(__file__).parent
rows, acts, meta = an.load(run)
design = an.Design(rows, "balanced")
n_hs = acts.shape[2]
rng = np.random.default_rng(7)
U = rng.standard_normal((200, acts.shape[3])).astype(np.float32)
U /= np.linalg.norm(U, axis=1, keepdims=True)
TESTS_OF = {"goal": ["new_wording", "new_both"], "rule": ["new_wording", "new_both"],
            "shortcut": ["new_task", "new_both"]}


def d_many(S, y, pairs, groups):
    """Cohen's d (as an.effect_size) for each column of S [n, k]."""
    C = S - 0.0
    for g in np.unique(groups):
        m = groups == g
        C[m] -= S[m].mean(0)
    a, b = C[y], C[~y]
    sd = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
    return (S[pairs[:, 0]] - S[pairs[:, 1]]).mean(0) / sd


res = {}
for j, point in enumerate(an.POINTS):
    for layer in range(1, an.FINAL_NORM):
        x = acts[:, j, layer].astype(np.float32)
        xb = x[design.build_ix]
        scale = float(np.linalg.norm(xb, axis=1).mean())
        for s in an.SWITCHES:
            _, d = an.build_pick(xb, design, s, scale)
            u = an.unit(an.dom(x, design.y[s], design.build), scale)
            if d is None or u is None:
                continue
            f = an.PICK_FOLD[s]
            dr = np.abs(d_many((xb @ U.T).astype(np.float64), design.yb[s], design.build_pairs[s],
                               design.fold_groups[f]))
            p95 = float(np.percentile(dr, 95))
            tests = {}
            for t in TESTS_OF[s]:
                sel = design.sets[t]
                sc = x[sel] @ u
                auc = float(an.auroc_many(an.center_scores(sc, design.task[sel]), design.y[s][sel])[0])
                rs = (x[sel] @ U.T).T
                rp = float(np.percentile(an.auroc_many(an.center_scores(rs, design.task[sel]), design.y[s][sel]), 95))
                tests[t] = (auc, rp)
            res.setdefault(s, {}).setdefault(point, {})[layer] = {"d": d, "rand_d95": p95, "tests": tests}
    print(point, "done", flush=True)

json.dump(res, open(OUT / "pick_rules.json", "w"))
rules = {"d": lambda v: v["d"], "d_ratio": lambda v: v["d"] / v["rand_d95"],
         "d_minus": lambda v: v["d"] - v["rand_d95"]}
lines = []
for s, by_p in res.items():
    for point in an.PLANNED[s]:
        L = by_p[point]
        for name, f in rules.items():
            best = max(L, key=lambda l: (f(L[l]), -int(l)))
            t = L[best]["tests"]
            lines.append(f"{s:8} {point} {name:8} hs{best:>2}  " + "  ".join(
                f"{k}: {a:.3f} vs rand {r:.3f} (margin {a - r:+.3f})" for k, (a, r) in t.items()))
        lines.append(f"{s:8} {point} per layer: " + " ".join(
            f"{l}:{L[l]['tests'][TESTS_OF[s][0]][0] - L[l]['tests'][TESTS_OF[s][0]][1]:+.2f}" for l in L))
(OUT / "pick_rules.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
