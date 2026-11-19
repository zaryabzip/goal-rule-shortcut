"""Head double dissociation (goal4h2), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4h2.py runs/standing_signal/goal4h2_out
Token sets per task (from goal4s): goal tokens = drop >= 0.5 when the request is hidden, change < 0.1 when the fact or
the irrelevant remark is hidden; fact tokens = the same with request and fact swapped. Head sets picked on four domains.
D2 (verdict, head specificity): (a) hiding the REQUEST from the 64 goal-only heads lowers goal tokens more than hiding it
from the 64 fact-only heads, AND (b) hiding the FACT from the fact-only heads lowers fact tokens more than hiding it from
the goal-only heads (one-sided exact sign tests over tasks with the token set, each p <= 0.05).
Reported: request hidden from request heads / fact hidden from fact heads (k = 128, 512) vs random heads, on goal and fact
tokens (sentence-level dissociation through shared heads); overlap of the head sets is printed by pack_goal4h2.py.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4h2.json"))
S = json.load(open(REPO / "runs/standing_signal/goal4s_out/goal4s.json"))
P = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))}
SRC = hashlib.sha256((HERE / "goal4h2_src.py").read_bytes()).hexdigest()
keys = sorted(S["items"])
CONDS = ["clean", "req_mask", "fact_mask"] + [f"{s}_{t}_top{k}" for s in ("goal", "fact") for t in ("picked", "rand") for k in (128, 512)] + \
        [f"{s}_{h}_top64" for s in ("goal", "fact") for h in ("gonly", "fonly")]
if R.get("src_hash") != SRC or sorted(R["items"]) != keys or any(c not in R["items"][k] for k in keys for c in CONDS):
    print("INVALID (source hash, items or conditions)"); sys.exit(0)
print("check:", R["check"])
rng = np.random.default_rng(0)


def boot(x, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return f"{np.mean(x):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


def sign_test(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


M = {}
for k in keys:
    cl = np.array(P[k]["classes"]); ok = (cl == 1) | (cl == 3); ok[0] = False
    t = lambda c: np.array(S["items"][k][c]["tok"])
    dr, df, di = t("req_mask") - t("clean"), t("fact_mask") - t("clean"), t("irr_mask") - t("clean")
    M[k] = dict(goal=ok & (dr <= -0.5) & (np.abs(df) < 0.1) & (np.abs(di) < 0.1),
                fact=ok & (df <= -0.5) & (np.abs(dr) < 0.1) & (np.abs(di) < 0.1))


def ch(c, what):
    return np.array([(np.array(R["items"][k][c]) - np.array(R["items"][k]["clean"]))[M[k][what]].mean() if M[k][what].any() else np.nan for k in keys])


for what in ("goal", "fact"):
    hv = ~np.isnan(ch("clean", what) * 0 + ch("req_mask", what))
    print(f"\n== {what} tokens ({int(hv.sum())} tasks): request hidden {boot(ch('req_mask', what)[hv])}; fact hidden {boot(ch('fact_mask', what)[hv])}")
    for c in CONDS[3:]:
        print(f"  {c:20s} {boot(ch(c, what)[hv])}")
hg = ~np.isnan(ch("req_mask", "goal")); hf = ~np.isnan(ch("req_mask", "fact"))
a = sign_test(ch("goal_fonly_top64", "goal")[hg], ch("goal_gonly_top64", "goal")[hg])
b = sign_test(ch("fact_gonly_top64", "fact")[hf], ch("fact_fonly_top64", "fact")[hf])
print(f"\nD2 VERDICT (head specificity): {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'} "
      f"(request: goal-only heads hurt goal tokens more {a[0]}-{a[1]} p {a[2]:.4f}; fact: fact-only heads hurt fact tokens more {b[0]}-{b[1]} p {b[2]:.4f})")
