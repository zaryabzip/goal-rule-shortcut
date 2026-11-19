"""Is the standing signal used? (goal4u), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4u.py runs/standing_signal/goal4u_out
Outcome: change vs clean of the goal-dependent tokens (from goal4s: drop >= 0.5 when the request is hidden, change < 0.1
when the fact or the irrelevant remark is hidden); reply and command tokens reported too.
U1 (the goal is carried forward in standing states): with the request hidden only from the agent's later work (late
    cut), goal-dependent tokens drop less than with the full request cut (per task, one-sided exact sign test p <= 0.05);
    the share kept = 1 - (late-cut drop / full-cut drop) is reported.
U2 (the general goal signal is what carries it): late cut + removing the other four domains' request subspace from the
    earlier states lowers goal-dependent tokens more than late cut + removing their irrelevant-remark subspace AND more
    than late cut + the same amount along a random direction (two one-sided sign tests, each p <= 0.05).
Reported: early cut (request hidden only from the earlier states; the later work can read it), the request-subspace
removal over prefix and region with and without the late cut, by domain.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4u.json"))
S = json.load(open(REPO / "runs/standing_signal/goal4s_out/goal4s.json"))
P = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))}
SRC = hashlib.sha256((HERE / "goal4u_src.py").read_bytes()).hexdigest()
CONDS = ["clean", "req_mask", "late_cut", "early_cut", "late_abl_req", "late_abl_irr", "late_abl_size", "late_abl_req_all", "abl_req_all"]
keys = sorted(S["items"])
if R.get("src_hash") != SRC or sorted(R["items"]) != keys or any(c not in R["items"][k] for k in keys for c in CONDS):
    print("INVALID (source hash, items or conditions)"); sys.exit(0)
print("check:", R["check"])
rng = np.random.default_rng(0)


def boot(x, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return f"{np.mean(x):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


def st(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


M = {}
for k in keys:
    cl = np.array(P[k]["classes"]); ok = (cl == 1) | (cl == 3); ok[0] = False
    t = lambda c: np.array(S["items"][k][c]["tok"])
    dr, df, di = t("req_mask") - t("clean"), t("fact_mask") - t("clean"), t("irr_mask") - t("clean")
    cmd = cl == 1; cmd[0] = False
    M[k] = dict(goal=ok & (dr <= -0.5) & (np.abs(df) < 0.1) & (np.abs(di) < 0.1), reply=cl == 3, commands=cmd)


def ch(c, what):
    return np.array([(np.array(R["items"][k][c]) - np.array(R["items"][k]["clean"]))[M[k][what]].mean() if M[k][what].any() else np.nan for k in keys])


dom = np.array([P[k]["kind"] for k in keys])
for what in ("goal", "reply", "commands"):
    hv = ~np.isnan(ch("req_mask", what))
    print(f"\n== {what} tokens ({int(hv.sum())} tasks), change vs clean:")
    for c in CONDS[1:]:
        print(f"  {c:17s} {boot(ch(c, what)[hv])}")
hv = ~np.isnan(ch("req_mask", "goal"))
full, late = ch("req_mask", "goal")[hv], ch("late_cut", "goal")[hv]
u1 = st(late, full)
print(f"\nshare of goal-dependent information kept under the late cut: {1 - late.sum() / full.sum():+.2f} (by domain: " +
      " ".join(f"{h} {1 - late[dom[hv] == h].sum() / full[dom[hv] == h].sum():+.2f}" for h in "CMFSE") + ")")
print(f"U1 VERDICT (later work gets the goal from the standing states): {'PASS' if u1[2] <= 0.05 else 'NOT SHOWN'} "
      f"(late cut drops less than the full cut in {u1[0]} vs {u1[1]} tasks, p {u1[2]:.4f})")
a, b_, c_ = ch("late_abl_req", "goal")[hv], ch("late_abl_irr", "goal")[hv], ch("late_abl_size", "goal")[hv]
u2a, u2b = st(b_, a), st(c_, a)
print(f"U2 VERDICT (removing the general goal signal from the standing states removes it): "
      f"{'PASS' if u2a[2] <= 0.05 and u2b[2] <= 0.05 else 'NOT SHOWN'} (vs irrelevant subspace {u2a[0]}-{u2a[1]} p {u2a[2]:.4f}; "
      f"vs size-matched random {u2b[0]}-{u2b[1]} p {u2b[2]:.4f}); share of the kept information removed by the request "
      f"subspace {(a.sum() - late.sum()) / (full.sum() - late.sum()) if full.sum() != late.sum() else float('nan'):+.2f}")
