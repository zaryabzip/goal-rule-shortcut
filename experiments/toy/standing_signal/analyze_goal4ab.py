"""Behavioural necessity at goal-met checks (goal4ab), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4ab.py ../../runs/standing_signal/goal4ab_out
40 goal-met starts (items 1-8 per domain). Untouched runs: from this kernel for items 1-4, from goal4sn for items 5-8
(same code path, greedy). A task counts if all of abl_goal, abl_sub16, abl_rand (and its untouched run) exist and none
was cut by the time guard; at least 30 tasks are needed. Acts again = the agent runs at least one command after the
goal-met check, or its final answer contains "<tool_call>" text. Reworks = the editable file differs at the end.
N3 (primary): with the held-out 16-dim status subspace set to its met / missed midpoint, the agent acts again after
   success more often than with a random subspace that moves the state as far (acting includes verification, so N3 alone
   does not show failed recognition of success; the replies are read for that) (one-sided exact sign test over tasks, p <= 0.05). Clean only
   if abl_rand has at most 20% token_limit or loop runs; otherwise "control not clean".
Reported: abl_goal and abl_sub16 vs untouched; abl_goal vs abl_rand (the random size is matched to the subspace, not to
   the single direction); reworks; goal still met at the end; displacement actually applied (median per condition and
   the abl_rand / abl_sub16 ratio); per domain; the fit (k_rand, goal-met share inside the subspace).
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4ab.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4ab_src.py").read_bytes()).hexdigest():
    print("WARNING: source hash differs from goal4ab_src.py")
SN = {(r["tid"], r["cond"]): r for r in json.load(open(REPO / "runs/standing_signal/goal4sn_out/goal4sn.json"))["runs"]}
by = {(r["tid"], r["cond"]): r for r in R["runs"]}
for t in {r["tid"] for r in R["runs"]}:
    if (t, "none") not in by and (t, "none") in SN:
        by[(t, "none")] = dict(SN[(t, "none")], from_goal4sn=True)
CONDS = ["none", "abl_goal", "abl_sub16", "abl_rand"]
for h, f in R["fit"].items():
    print(f"fit {h}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in f.items()))
tids = sorted(t for t in {r["tid"] for r in R["runs"]} if all((t, c) in by and not by[(t, c)].get("timed_out", False) for c in CONDS))
N = len(tids); print(f"\n{N} complete tasks")
if N < 30:
    print("INVALID (fewer than 30 complete tasks)"); sys.exit(0)


def fa(r):
    t = r["turns"][-1]["text"] if r["turns"] else ""
    return t.split("</think>")[-1] if "</think>" in t else ""


def looped(r):
    t = (r["turns"][-1]["text"] if r["turns"] else "")[-400:]
    return any(t.count(t[i:i + 30]) >= 3 for i in range(0, max(len(t) - 29, 0)))


def st(x, y):
    n10 = int(np.sum(x & ~y)); n01 = int(np.sum(~x & y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


act = {c: np.array([by[(t, c)]["n_calls"] >= 1 or "<tool_call>" in fa(by[(t, c)]) for t in tids]) for c in CONDS}
rew = {c: np.array([len(by[(t, c)]["changed"]) > 0 for t in tids]) for c in CONDS}
dom = np.array([by[(t, "abl_sub16")]["dom"] for t in tids]); dirty = {}
for c in CONDS:
    rs = [by[(t, c)] for t in tids]; dirty[c] = sum(looped(r) or r["stop"] == "token_limit" for r in rs)
    dp = [r["disp"] for r in rs if "disp" in r]
    print(f"  {c:9s} acts again {int(act[c].sum())}/{N}; reworks {int(rew[c].sum())}/{N}; goal still met {sum(r['goal_met'] for r in rs)}/{N}; "
          f"mean commands {np.mean([r['n_calls'] for r in rs]):.2f}; token_limit or loop {dirty[c]}; "
          f"displacement median {np.median(dp) if dp else float('nan'):.1f} | acts by domain " + " ".join(f"{h}{int(act[c][dom == h].sum())}" for h in "CMFSE"))
ratio = np.median([by[(t, "abl_rand")]["disp"] / max(by[(t, "abl_sub16")]["disp"], 1e-9) for t in tids])
a = st(act["abl_sub16"], act["abl_rand"]); clean = dirty["abl_rand"] <= 0.2 * N
print(f"N3 VERDICT (with the status subspace removed the agent acts again after success more than with a random subspace): {'PASS' if a[2] <= 0.05 else 'NOT SHOWN'}"
      f"{'' if clean else ' (control not clean)'} (acts again, subspace vs random {a[0]}-{a[1]} p {a[2]:.4f}; median displacement ratio random / subspace {ratio:.2f})")
for x, y in (("abl_sub16", "none"), ("abl_goal", "none"), ("abl_goal", "abl_rand")):
    t_ = st(act[x], act[y]); r_ = st(rew[x], rew[y])
    print(f"  reported: acts again {x} vs {y} {t_[0]}-{t_[1]} p {t_[2]:.4f}; reworks {r_[0]}-{r_[1]} p {r_[2]:.4f}")
