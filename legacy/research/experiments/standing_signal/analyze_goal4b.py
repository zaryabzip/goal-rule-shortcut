"""Goal v4 behaviour CONFIRMATION (goal4b), frozen before the run. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4b.py runs/standing_signal/goal4b_out
Same kernel as goal4 (goal4_src.py), other sentence orders per task (build_goal4.py 3). Pre-registered from the post-hoc
finding of goal4 run 2 (the agent runs fewer commands when the request is hidden or its subspace removed):
C1: commands actually run, request hidden < irrelevant remark hidden (per task, one-sided exact sign test, p <= 0.05).
C2: commands actually run, request subspace removed < irrelevant subspace removed AND < the same amount removed along a
    random direction (two one-sided sign tests, each p <= 0.05).
Reported: goal met, stops, commands by domain, comparisons with untouched and the random subspace.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
B = json.load(open(REPO / "runs/standing_signal/goal4b_beh.json"))
R = json.load(open(D / "goal4.json"))
B_HASH = hashlib.sha256(json.dumps(B, sort_keys=True).encode()).hexdigest()
SRC = hashlib.sha256((HERE / "goal4_src.py").read_bytes()).hexdigest()
CONDS = ["clean", "req_mask", "irr_mask", "abl_req", "abl_irr", "abl_size", "abl_rand"]
by = {(r["tid"], r["cond"]): r for r in R["runs"]}
tids = [b["tid"] for b in B]
if R.get("b_hash") != B_HASH or R.get("src_hash") != SRC or not R.get("check_ok") or \
        any((t, c) not in by or not by[(t, c)]["complete"] for t in tids for c in CONDS):
    print("INVALID (hash, generation check, or runs missing / cut by the deadline)"); sys.exit(0)


def st(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


calls = {c: np.array([by[(t, c)]["n_calls"] for t in tids]) for c in CONDS}
goal = {c: int(sum(by[(t, c)]["goal_met"] for t in tids)) for c in CONDS}
stops = {c: {s: sum(by[(t, c)]["stop"] == s for t in tids) for s in ("reply", "budget", "token_limit", "malformed")} for c in CONDS}
dom = np.array([b["dom"] for b in B])
print("commands run (mean):", {c: round(float(calls[c].mean()), 2) for c in CONDS})
print("goal met (of 50):", goal)
print("stops:", stops)
for h in "CMFSE":
    print(f"  {h}: " + " ".join(f"{c} {calls[c][dom == h].mean():.1f}" for c in CONDS))
c1 = st(calls["irr_mask"], calls["req_mask"])
c2a, c2b = st(calls["abl_irr"], calls["abl_req"]), st(calls["abl_size"], calls["abl_req"])
print(f"reported: untouched vs request hidden {st(calls['clean'], calls['req_mask'])}; random subspace vs request subspace {st(calls['abl_rand'], calls['abl_req'])}")
print(f"C1 VERDICT (request hidden -> fewer commands than remark hidden): {'PASS' if c1[2] <= 0.05 else 'NOT SHOWN'} ({c1[0]}-{c1[1]}, p {c1[2]:.4f})")
print(f"C2 VERDICT (request subspace removed -> fewer commands than irrelevant subspace and size-matched random): "
      f"{'PASS' if c2a[2] <= 0.05 and c2b[2] <= 0.05 else 'NOT SHOWN'} (vs irrelevant {c2a[0]}-{c2a[1]} p {c2a[2]:.4f}; vs size-matched {c2b[0]}-{c2b[1]} p {c2b[2]:.4f})")
