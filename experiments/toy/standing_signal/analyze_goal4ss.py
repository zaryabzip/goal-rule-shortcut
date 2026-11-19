"""Held-out status subspace: can the model do without it? (goal4ss), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4ss.py ../../runs/standing_signal/goal4ss_out
Same pairs, inclusion rule and closure as goal4nc part A: per pair g = log P(<tool_call>) met - missed; pairs with a
clean gap <= -1 nat; closure = 1 - g/g0; averaged per TASK, tests over tasks. The status subspace for a pair's domain
is fitted only on the other three domains (held out).
S1 (primary, k = 8 fixed before the run): clamping the held-out 8-dim status subspace at module 23 closes the gap
   more than a random subspace holding about the same amount of that pair's difference (one-sided exact sign test over
   tasks, p <= 0.05), the mean task closure is at least 0.5 ("the model cannot do without it"), and at least 3 of the
   4 domains have a mean task closure of at least 0.25. Reported: the curve over k = 1..32 with its random controls,
   the smallest k reaching 0.5, the held-out share of the pair difference inside the subspace, how much of the
   goal-met direction lies inside it, the goal-met direction alone, the full state, met / missed prompt shifts, energies.
Caveat fixed before the run: within a pair only the target number differs, so the pair difference holds the trace of
   the target value as well as the met / missed status; the held-out domains state targets in different units.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1])
R = json.load(open(D / "goal4ss.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4ss_src.py").read_bytes()).hexdigest():
    print("WARNING: source hash differs from goal4ss_src.py")
print("checks", R["check"]); KS = R["ks"]; A = R["A"]
if len(A) != 78 or {a["dom"] for a in A} != set("MFSE"):
    print(f"INVALID ({len(A)} of 78 pairs; S1 needs all of them)"); sys.exit(0)


def st(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


g0 = np.array([a["clean"][0] - a["clean"][1] for a in A]); use = g0 <= -1; ix = np.nonzero(use)[0]
tid = np.array([a["tid"] for a in A])[use]; TT = sorted(set(tid)); dmap = {a["tid"]: a["dom"] for a in A}
dom = np.array([dmap[t] for t in TT])
print(f"pairs with clean gap <= -1: {len(ix)} from {len(TT)} tasks; mean clean gap {g0[use].mean():+.2f}")
CONDS = [f"{w}{k}" for k in KS for w in ("sub", "rand")] + ["goal", "full"]
clp = {c: 1 - np.array([a[c][0] - a[c][1] for a in A])[use] / g0[use] for c in CONDS}
clo = {c: np.array([clp[c][tid == t].mean() for t in TT]) for c in CONDS}
for h, f in R["fit"].items():
    print(f"  fit for held-out {h}: rows {f['n_fit_rows']}; held-out share of pair difference " +
          " ".join(f"k{k} {f['heldout_share'][str(k)]:.3f}" for k in KS) + " | goal-met inside " +
          " ".join(f"k{k} {f['goalmet_in_sub'][str(k)]:.2f}" for k in KS))
print("\n  k   status-subspace closure   random closure   sign test (tasks)   per-pair share   random k   met dlogP / missed dlogP")
for k in KS:
    s_, r_ = clo[f"sub{k}"], clo[f"rand{k}"]; t = st(s_, r_)
    dm = np.mean([A[i][f"sub{k}"][0] - A[i]["clean"][0] for i in ix]); dn = np.mean([A[i][f"sub{k}"][1] - A[i]["clean"][1] for i in ix])
    print(f"  {k:2d}   {s_.mean():+.3f} (med {np.median(s_):+.3f})       {r_.mean():+.3f}           {t[0]}-{t[1]} p {t[2]:.4f}"
          f"     {np.mean([A[i]['share'][str(k)] for i in ix]):.3f}          {np.mean([A[i]['krand'][str(k)] for i in ix]):6.0f}     {dm:+.2f} / {dn:+.2f}"
          f"   | by domain " + " ".join(f"{h}{s_[dom == h].mean():+.2f}" for h in "MFSE"))
for c in ("goal", "full"):
    print(f"  {c:4s} closure {clo[c].mean():+.3f} | by domain " + " ".join(f"{h}{clo[c][dom == h].mean():+.2f}" for h in "MFSE"))
print("  energy removed (median per pair): " + " ".join(f"{c} {np.median([A[i]['energy'][c] for i in ix]):.0f}" for c in [f"sub{k}" for k in (1, 8, 32)] + [f"rand{k}" for k in (1, 8, 32)] + ["goal"]))
reach = [k for k in KS if clo[f"sub{k}"].mean() >= 0.5 and st(clo[f"sub{k}"], clo[f"rand{k}"])[2] <= 0.05]
print(f"  smallest k with closure >= 0.5 and above random: {reach[0] if reach else 'none up to 32'}")
s8, r8 = clo["sub8"], clo["rand8"]; t8 = st(s8, r8); dpos = sum(s8[dom == h].mean() >= 0.25 for h in "MFSE")
ok = t8[2] <= 0.05 and s8.mean() >= 0.5 and dpos >= 3
print(f"S1 VERDICT (model cannot do without the held-out 8-dim status subspace): {'PASS' if ok else 'NOT SHOWN'} "
      f"(vs same-energy random {t8[0]}-{t8[1]} p {t8[2]:.4f}; mean task closure {s8.mean():+.3f}; domains >= 0.25: {dpos}/4; n tasks {len(TT)})")
