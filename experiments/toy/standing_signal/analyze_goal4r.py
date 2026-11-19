"""Is the goal retrieved as the general signal, and is that signal used? (goal4r), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4r.py runs/standing_signal/goal4r_out
Outcomes per task: change vs clean (or vs the request cut for steering) of goal-dependent tokens (from goal4s), final
reply tokens and command tokens.
R1 (retrieval writes the goal as the general signal, and the model uses it): removing the request subspace from what the
    top 512 request-reading heads write lowers goal-dependent tokens more than removing the irrelevant-remark subspace AND
    more than the same amount along a random direction, from the same heads (one-sided sign tests, each p <= 0.05).
R2 (the general signal alone is enough to bring part of the goal back): with the request hidden, adding the general goal
    vector at layer 18 (1x) raises the final reply more than adding the irrelevant vector AND more than a random vector of
    the same norm (one-sided sign tests, each p <= 0.05). Reported: 4x, goal-dependent tokens, commands, recovery share.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4r.json"))
S = json.load(open(REPO / "runs/standing_signal/goal4s_out/goal4s.json"))
P = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))}
SRC = hashlib.sha256((HERE / "goal4r_src.py").read_bytes()).hexdigest()
CONDS = ["clean", "req_mask"] + [f"{s}_{k}" for s in ("req_top512", "req_top128") for k in ("req", "irr", "size")] + \
        [f"steer{x}_{k}" for x in (1, 4) for k in ("req", "irr", "rand")]
keys = sorted(S["items"])
if R.get("src_hash") != SRC or sorted(R["items"]) != keys or any(c not in R["items"][k] for k in keys for c in CONDS):
    print("INVALID (source hash, items or conditions)"); sys.exit(0)
print("check:", R["check"], "| goal vector norms at L18:", {h: round(v, 2) for h, v in R["goal_vec_norm"].items()})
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


def ch(c, what, base="clean"):
    return np.array([(np.array(R["items"][k][c]) - np.array(R["items"][k][base]))[M[k][what]].mean() if M[k][what].any() else np.nan for k in keys])


for what in ("goal", "reply", "commands"):
    hv = ~np.isnan(ch("req_mask", what))
    full = ch("req_mask", what)[hv]
    print(f"\n== {what} tokens ({int(hv.sum())} tasks). Request hidden: {boot(full)}")
    for c in CONDS[2:8]:
        x = ch(c, what)[hv]
        print(f"  {c:16s} {boot(x)}  share of the full cut {x.sum() / full.sum():+.2f}")
    print("  steering (change vs the request cut; recovery share = gain / what the cut removed):")
    for c in CONDS[8:]:
        g = ch(c, what, base="req_mask")[hv]
        print(f"  {c:16s} {boot(g)}  recovery {g.sum() / -full.sum():+.2f}")
hv = ~np.isnan(ch("req_mask", "goal"))
a, b_, c_ = (ch(f"req_top512_{k}", "goal")[hv] for k in ("req", "irr", "size"))
r1a, r1b = st(b_, a), st(c_, a)
print(f"\nR1 VERDICT (removing the general goal signal from what the reading heads write hurts goal tokens more than controls): "
      f"{'PASS' if r1a[2] <= 0.05 and r1b[2] <= 0.05 else 'NOT SHOWN'} (vs irrelevant subspace {r1a[0]}-{r1a[1]} p {r1a[2]:.4f}; "
      f"vs size-matched random {r1b[0]}-{r1b[1]} p {r1b[2]:.4f})")
hr = ~np.isnan(ch("req_mask", "reply"))
g, i_, rr = (ch(f"steer1_{k}", "reply", base="req_mask")[hr] for k in ("req", "irr", "rand"))
r2a, r2b = st(g, i_), st(g, rr)
print(f"R2 VERDICT (adding the general goal vector back with the request hidden brings the reply back more than controls): "
      f"{'PASS' if r2a[2] <= 0.05 and r2b[2] <= 0.05 else 'NOT SHOWN'} (vs irrelevant vector {r2a[0]}-{r2a[1]} p {r2a[2]:.4f}; "
      f"vs random vector {r2b[0]}-{r2b[1]} p {r2b[2]:.4f})")
