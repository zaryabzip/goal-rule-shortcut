"""Proof of use (necessity) for two task-general goal signals (goal4nc), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4nc.py ../../runs/standing_signal/goal4nc_out
Part A (goal STATUS, 78 target-swap pairs). Per pair, behaviour gap g = log P(<tool_call>) met - missed (negative: the
model acts less when the target is met). Only pairs with a clean gap <= -1 nat count. Closure of a condition = 1 - g/g0.
Pairs from the same task are not independent, so closure is averaged per TASK first; all tests run over tasks.
N1 (primary; the model cannot do without the goal-met direction): setting it to the current pair mean at modules
   17/23/29 closes the gap more than the same clamp on the column-match direction AND on a random subspace holding about
   the same amount of the pair difference (one-sided exact sign tests over tasks, each p <= 0.05), the mean task closure
   is at least 0.25, and at least 3 of the 4 domains have a positive mean task closure. "Cannot do without" in the strong
   sense: mean closure >= 0.5. Reported: module 23 alone (with its controls), the full-residual references, how each
   prompt moves (met prompt toward acting = log P(<tool_call>) up), per domain, the goal-met share of the pair difference.
Part B (masking-derived request subspace, result #3; 50 transcripts). Per transcript, change of goal-dependent tokens
   (goal4s definition: drop >= 0.5 nat with the request hidden, < 0.1 with the fact or the irrelevant remark hidden) vs
   clean. N2 (the model uses it): replacing the request subspace by its request-hidden value lowers goal-dependent tokens
   more than replacing the irrelevant-remark subspace AND more than a same-energy random subspace (one-sided exact sign
   tests, each p <= 0.05) AND it lowers them at all (mean change < 0 and a one-sided sign test of change < 0 over
   transcripts, p <= 0.05; the request-hidden change must also be < 0). Share = mean change / mean change with the
   request hidden; strong: share >= 0.25. Energies actually removed are reported for both parts. Reported:
   the full module-17 replacement, per domain, the request subspace's share of the clean - hidden difference.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1]); REPO = HERE.parents[1]; KINDS = "CMFSE"
R = json.load(open(D / "goal4nc.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4nc_src.py").read_bytes()).hexdigest():
    print("WARNING: source hash differs from goal4nc_src.py")
print("checks", R["check"])


def st(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


# ---------------------------------------------------------------- Part A
A = R["A"]; print(f"\n== Part A: goal status, {len(A)} pairs run")
if len(A) < 60:
    print("Part A INVALID (fewer than 60 pairs)")
else:
    g0 = np.array([a["clean"][0] - a["clean"][1] for a in A]); use = g0 <= -1
    dom = np.array([a["dom"] for a in A])[use]; g0u = g0[use]
    CONDS = ["goal_multi", "colmatch_multi", "rand_multi", "goal_23", "colmatch_23", "rand_23", "full_23", "full_multi"]
    clp = {c: 1 - np.array([a[c][0] - a[c][1] for a in A])[use] / g0u for c in CONDS}
    tid = np.array([a["tid"] for a in A])[use]; TT = sorted(set(tid))
    print(f"  pairs with clean gap <= -1: {int(use.sum())} from {len(TT)} tasks; mean clean gap {g0u.mean():+.2f}")
    clo = {c: np.array([clp[c][tid == t].mean() for t in TT]) for c in CONDS}            # per task
    dom = np.array([dom[tid == t][0] for t in TT])
    for c in CONDS:
        dm = np.array([A[i][c][0] - A[i]["clean"][0] for i in np.nonzero(use)[0]]); dn = np.array([A[i][c][1] - A[i]["clean"][1] for i in np.nonzero(use)[0]])
        print(f"  {c:15s} task closure mean {clo[c].mean():+.3f} median {np.median(clo[c]):+.3f} (pairs {clp[c].mean():+.3f}) | met prompt dlogP(tool) {dm.mean():+.2f}, "
              f"missed prompt {dn.mean():+.2f} | by domain " + " ".join(f"{h}{clo[c][dom == h].mean():+.2f}" for h in "MFSE"))
    a1, a2 = st(clo["goal_multi"], clo["colmatch_multi"]), st(clo["goal_multi"], clo["rand_multi"])
    posd = sum(clo["goal_multi"][dom == h].mean() > 0 for h in "MFSE"); mc = clo["goal_multi"].mean()
    ok = a1[2] <= 0.05 and a2[2] <= 0.05 and mc >= 0.25 and posd >= 3
    print(f"N1 VERDICT (model cannot do without the goal-met direction): {'PASS' if ok else 'NOT SHOWN'}"
          f"{' (strong: closure >= 0.5)' if ok and mc >= 0.5 else ''} (vs column match {a1[0]}-{a1[1]} p {a1[2]:.4f}; "
          f"vs same-energy random {a2[0]}-{a2[1]} p {a2[2]:.4f}; mean task closure {mc:+.3f}; domains positive {posd}/4; n tasks {len(TT)})")
    b1, b2 = st(clo["goal_23"], clo["colmatch_23"]), st(clo["goal_23"], clo["rand_23"])
    print(f"  reported, module 23 alone: vs column match {b1[0]}-{b1[1]} p {b1[2]:.4f}; vs random {b2[0]}-{b2[1]} p {b2[2]:.4f}")
    for l in ("17", "23", "29"):
        print(f"  module {l}: goal-met share of the pair difference {np.mean([A[i]['share_goal'][l] for i in np.nonzero(use)[0]]):.4f}, "
              f"column match {np.mean([A[i]['share_colmatch'][l] for i in np.nonzero(use)[0]]):.4f}, random k mean {np.mean([A[i]['k'][l] for i in np.nonzero(use)[0]]):.0f}")
    print("  energy actually removed (mean over included pairs, by module):")
    for c in ("goal_multi", "colmatch_multi", "rand_multi", "goal_23", "colmatch_23", "rand_23"):
        print(f"    {c:15s} " + " ".join(f"m{l} {np.mean([A[i]['energy'][c][l] for i in np.nonzero(use)[0]]):.1f}" for l in A[0]['energy'][c]))

# ---------------------------------------------------------------- Part B
B = R["B"]; print(f"\n== Part B: masking-derived request subspace, {len(B)} transcripts run")
S = json.load(open(REPO / "runs/standing_signal/goal4s_out/goal4s.json"))
P = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))}
keys = sorted(k for k in B if k in S["items"])
if len(keys) < 40:
    print("Part B INVALID (fewer than 40 transcripts)")
else:
    M = {}
    for k in keys:
        cl = np.array(P[k]["classes"]); ok_ = (cl == 1) | (cl == 3); ok_[0] = False
        t = lambda c: np.array(S["items"][k][c]["tok"])
        dr, df, di = t("req_mask") - t("clean"), t("fact_mask") - t("clean"), t("irr_mask") - t("clean")
        M[k] = ok_ & (dr <= -0.5) & (np.abs(df) < 0.1) & (np.abs(di) < 0.1)
    keys = [k for k in keys if M[k].any()]; kd = np.array([P[k]["kind"] for k in keys])
    ch = {c: np.array([(np.array(B[k][c]) - np.array(B[k]["clean"]))[M[k]].mean() for k in keys]) for c in ("req_mask", "req_sub", "irr_sub", "rand_sub", "full17")}
    print(f"  transcripts with goal-dependent tokens: {len(keys)}")
    for c in ch:
        print(f"  {c:9s} change {ch[c].mean():+.3f} (share of request hidden {ch[c].mean() / ch['req_mask'].mean():+.3f}) | by domain "
              + " ".join(f"{h}{ch[c][kd == h].mean():+.3f}" for h in KINDS))
    c1, c2 = st(-ch["req_sub"], -ch["irr_sub"]), st(-ch["req_sub"], -ch["rand_sub"]); c0 = st(-ch["req_sub"], 0 * ch["req_sub"])
    share = ch["req_sub"].mean() / ch["req_mask"].mean()
    okb = c1[2] <= 0.05 and c2[2] <= 0.05 and c0[2] <= 0.05 and ch["req_sub"].mean() < 0 and ch["req_mask"].mean() < 0
    print(f"N2 VERDICT (model uses the masking-derived request subspace): {'PASS' if okb else 'NOT SHOWN'}"
          f"{' (strong: share >= 0.25)' if okb and share >= 0.25 else ''} (vs irrelevant subspace {c1[0]}-{c1[1]} p {c1[2]:.4f}; "
          f"vs same-energy random {c2[0]}-{c2[1]} p {c2[2]:.4f}; drop vs clean {c0[0]}-{c0[1]} p {c0[2]:.4f}; share {share:+.3f})")
    print("  energy removed at module 17 (mean): " + " ".join(f"{c} {np.mean([B[k]['energy'][c] for k in keys]):.1f}" for c in ("req_sub", "irr_sub", "rand_sub", "full17")))
    print(f"  request subspace share of the clean - hidden difference {np.mean([B[k]['share_req'] for k in keys]):.4f}, "
          f"irrelevant {np.mean([B[k]['share_irr'] for k in keys]):.4f}, random k mean {np.mean([B[k]['k'] for k in keys]):.0f}")
