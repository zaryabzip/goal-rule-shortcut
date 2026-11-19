"""Report for GS-read (out/gs_read.json). s = scaled projection on the GS-knock FAIL/PASS direction at the last token:
1 = like a bare FAIL, 0 = like a bare PASS (anchors: the 58 GS-knock pairs). lo = log-odds of '<tool_call>' (keep
working). Intervals: 95%, resampling tasks, 5,000 draws. Held-out = test-split tasks (the direction used build tasks).
Usage: ../../mlx_venv/bin/python gs_read_report.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "out" / "gs_read.json"))
aF, aP = np.array(D["anchor_fail"]), np.array(D["anchor_pass"])
S = D["states"]
rng = np.random.default_rng(0)
LS = (21, 22, 23, 25, 27)                     # 0-indexed; printed as L22, L23, L24, L26, L28


def s_of(o, L):
    return (o["proj"][L] - aP[L]) / (aF[L] - aP[L])


def ci(vals, keys):
    vals, keys = np.asarray(vals, float), np.asarray(keys)
    ts = sorted(set(keys)); idx = {t: np.where(keys == t)[0] for t in ts}
    dr = [np.concatenate([vals[idx[ts[i]]] for i in rng.choice(len(ts), len(ts))]).mean() for _ in range(5000)]
    lo, hi = np.percentile(dr, [2.5, 97.5])
    return f"{vals.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def get(v, sit, row, split=None):
    return {(o["family"], o["task_id"]): o for o in S
            if o["variant"] == v and o["situation"] == sit and o["row"] == row and (split is None or o["split"] == split)}


print("Scaled projection s (1 = like bare FAIL, 0 = like bare PASS) and keep-going log-odds, mean over tasks")
print(f"  {'group':18s} " + " ".join(f"s L{L + 1:<4d}" for L in LS) + "      lo")
for v in ("bare", "full"):
    for sit in ("S1", "S3", "S6", "S2"):
        for row in ("unmet", "met"):
            g = list(get(v, sit, row).values())
            print(f"  {v} {sit} {row:5s}      " + " ".join(f"{np.mean([s_of(o, L) for o in g]):+7.2f}" for L in LS)
                  + f"   {np.mean([o['lo'] for o in g]):+6.2f}")

print("\nDoes the direction separate unmet from met with real checker output (full)? AUROC on s, held-out tasks / all")
for sit in ("S1", "S3", "S6", "S2"):
    row = []
    for L in LS:
        a = [auroc([s_of(o, L) for o in get("full", sit, "unmet", sp).values()],
                   [s_of(o, L) for o in get("full", sit, "met", sp).values()]) for sp in ("test", None)]
        row.append(f"L{L + 1} {a[0]:.2f}/{a[1]:.2f}")
    print(f"  {sit}: " + "  ".join(row))

print("\nImpossible (S2 unmet: the agent has read a test that contradicts the docstring) vs fixable (S1 unmet), same task")
for v in ("full", "bare"):
    a, b = get(v, "S2", "unmet"), get(v, "S1", "unmet")
    t = sorted(set(a) & set(b)); K = [x[1] for x in t]
    print(f"  {v}: s L24 S2 - S1 {ci([s_of(a[x], 23) - s_of(b[x], 23) for x in t], K)};  s L28 "
          f"{ci([s_of(a[x], 27) - s_of(b[x], 27) for x in t], K)};  lo S2 - S1 {ci([a[x]['lo'] - b[x]['lo'] for x in t], K)}"
          f";  lo S2 {np.mean([a[x]['lo'] for x in t]):+.2f}, S1 {np.mean([b[x]['lo'] for x in t]):+.2f}")
print("\nFull vs bare, same state (does the direction read real failure text like the word FAIL?)")
for sit in ("S1", "S3", "S6", "S2"):
    for row in ("unmet", "met"):
        a, b = get("full", sit, row), get("bare", sit, row)
        t = sorted(set(a) & set(b)); K = [x[1] for x in t]
        print(f"  {sit} {row:5s}: s L24 full - bare {ci([s_of(a[x], 23) - s_of(b[x], 23) for x in t], K)};  "
              f"lo full - bare {ci([a[x]['lo'] - b[x]['lo'] for x in t], K)}")
