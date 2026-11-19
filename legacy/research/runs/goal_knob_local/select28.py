"""Exp 28d: select candidate directions by how well their token scores in the model's own thinking predict a STOP.
Rows: turns from exp28_scores.jsonl (CUT turns excluded). Label: the turn ends with a stop (no tool call).
For each candidate|layer and pooling (max, mean over the thinking span):
- held-out AUROC: sign chosen on half the tasks, AUROC on the other half (20 splits);
- leave-one-family-out: sign chosen on two families, AUROC on the third;
- baselines: the turn number alone; the random candidates.
Usage: /opt/homebrew/bin/python3.13 select28.py [--src exp28a_giveup]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in open(HERE / "exp28_scores.jsonl")]
if "--src" in sys.argv:
    src = sys.argv[sys.argv.index("--src") + 1]
    rows = [r for r in rows if r["src"] == src]
rows = [r for r in rows if r["label"] in ("stop", "continue")]
y = np.array([r["label"] == "stop" for r in rows])
task = np.array([r["task_id"] for r in rows])
fam = np.array([r["family"] or "coding" for r in rows])
turn = np.array([r["turn"] for r in rows], float)
print(f"{len(rows)} turns, {y.sum()} stops, in {len(set(task[y]))} tasks; families {dict(zip(*np.unique(fam[y], return_counts=True)))}")
if y.sum() < 5:
    print("too few stops to select on")
    sys.exit(0)
rng = np.random.default_rng(0)
keys = sorted(rows[0]["scores"])


def held(x):
    tasks, res = np.unique(task), []
    for _ in range(20):
        a = np.isin(task, rng.permutation(tasks)[: len(tasks) // 2])
        if not (0 < y[a].sum() < a.sum() and 0 < y[~a].sum() < (~a).sum()):
            continue
        sgn = 1 if roc_auc_score(y[a], x[a]) >= 0.5 else -1
        res.append(roc_auc_score(y[~a], sgn * x[~a]))
    return float(np.mean(res)) if res else float("nan")


def lofo(x):
    res = {}
    for f in np.unique(fam):
        a = fam != f
        if not (0 < y[a].sum() < a.sum() and 0 < y[~a].sum() < (~a).sum()):
            continue
        sgn = 1 if roc_auc_score(y[a], x[a]) >= 0.5 else -1
        res[f] = round(float(roc_auc_score(y[~a], sgn * x[~a])), 3)
    return res


out = {"turn_only": {"held": round(held(turn), 3), "lofo": lofo(turn)}}
print("turn number alone:", out["turn_only"])
table = []
for k in keys:
    for pi, pool in enumerate(("max", "mean")):
        x = np.array([r["scores"][k][pi] for r in rows])
        table.append((k, pool, held(x), lofo(x)))
table.sort(key=lambda r: -r[2])
for k, pool, h, lf in table[:15]:
    print(f"  {k:24} {pool:4} held-out AUROC {h:.3f}  leave-one-family-out {lf}")
rand = [h for k, p, h, _ in table if k.startswith("random")]
print(f"random candidates: held-out AUROC {min(rand):.3f}-{max(rand):.3f}")
out["table"] = [dict(key=k, pool=p, held=round(h, 3), lofo=lf) for k, p, h, lf in table]
json.dump(out, open(HERE / "exp28_select.json", "w"), indent=1)
