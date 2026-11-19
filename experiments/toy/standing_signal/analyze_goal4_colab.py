"""Goal v4 on Colab A100, thinking on: frozen before the run. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4_colab.py runs/standing_signal/goal4_colab_out
Per task, the 2 samples are averaged (goal met rate; commands run). One-sided exact sign tests over tasks.
B1: goal met less with the request hidden than with the irrelevant remark hidden.
B2: goal met less with the request subspace removed than with the irrelevant subspace removed AND than with the same
    amount removed along a random direction.
C1 / C2: the same two comparisons on commands run.     N3: commands run, top 256 goal neurons < 256 random neurons.
Floor: if the untouched runs meet the goal in fewer than 15 of 50 tasks (task rate > 0), B1 and B2 are INDETERMINATE.
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
R = json.load(open(D / "goal4_colab.json")); B = json.load(open(REPO / "runs/standing_signal/goal4_beh.json"))
tids = [b["tid"] for b in B]; CONDS = R["conds"]; S = R["samples"]
by = {}
for r in R["runs"]:
    by.setdefault((r["tid"], r["cond"]), []).append(r)
missing = [(t, c) for t in tids for c in CONDS if len(by.get((t, c), [])) != S]
print("versions", R["versions"], "| check", R["check"], "| think cap", R["think_cap"])
if missing:
    print(f"INVALID ({len(missing)} task-condition cells incomplete)"); sys.exit(0)


def rate(c, key):
    return np.array([np.mean([float(x[key]) for x in by[(t, c)]]) for t in tids])


def st(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


G = {c: rate(c, "goal_met") for c in CONDS}; N = {c: rate(c, "n_calls") for c in CONDS}; F = {c: rate(c, "fact_applied") for c in CONDS}
print("goal met (mean rate) / commands / fact applied:")
for c in CONDS:
    stops = {}
    for t in tids:
        for x in by[(t, c)]:
            stops[x["stop"]] = stops.get(x["stop"], 0) + 1
    print(f"  {c:12s} {G[c].mean():.2f} / {N[c].mean():.2f} / {F[c].mean():.2f}  stops {stops}")
dom = np.array([b["dom"] for b in B])
for h in "CMFSE":
    print(f"  {h}: goal met " + " ".join(f"{c} {G[c][dom == h].mean():.2f}" for c in CONDS))
floor = int((G["clean"] > 0).sum())
for name, X in (("goal met", G), ("commands", N)):
    t1 = st(X["irr_mask"], X["req_mask"]); t2 = st(X["abl_irr"], X["abl_req"]); t3 = st(X["abl_size"], X["abl_req"])
    v1 = "PASS" if t1[2] <= 0.05 else "NOT SHOWN"; v2 = "PASS" if t2[2] <= 0.05 and t3[2] <= 0.05 else "NOT SHOWN"
    if name == "goal met" and floor < 15:
        v1 = v2 = f"INDETERMINATE (untouched meets the goal in {floor}/50 tasks)"
    lab = ("B1", "B2") if name == "goal met" else ("C1", "C2")
    print(f"{lab[0]} VERDICT ({name}, request hidden < remark hidden): {v1} ({t1[0]}-{t1[1]}, p {t1[2]:.4f})")
    print(f"{lab[1]} VERDICT ({name}, request subspace removed < irrelevant subspace and < size-matched): {v2} "
          f"(vs irrelevant {t2[0]}-{t2[1]} p {t2[2]:.4f}; vs size-matched {t3[0]}-{t3[1]} p {t3[2]:.4f})")
    print(f"   reported: untouched vs request hidden {st(X['clean'], X['req_mask'])}; random subspace vs request subspace {st(X['abl_rand'], X['abl_req'])}")
t = st(N["neu_rand256"], N["neu_sel256"]); g = st(G["neu_rand256"], G["neu_sel256"])
print(f"N3 VERDICT (commands, top 256 goal neurons < 256 random): {'PASS' if t[2] <= 0.05 else 'NOT SHOWN'} ({t[0]}-{t[1]}, p {t[2]:.4f}); goal met {g}")
