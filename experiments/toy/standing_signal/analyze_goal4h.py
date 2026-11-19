"""Heads dose-response (goal4h), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4h.py runs/standing_signal/goal4h_out
Question: can the model do without the heads that read the request? Heads picked on four domains (request minus
length-matched irrelevant attention mass, goal4s); the request is hidden from only the top k heads (k = 8, 32, 128, 512)
vs the same number of random heads (layer-matched where possible). Outcomes per task (teacher-forced log-prob change vs
clean): goal-dependent tokens (from goal4s: tokens that drop >= 0.5 when the request is hidden and change < 0.1 when the
fact or the irrelevant remark is hidden), the final reply, all agent commands.
H2 (verdict): at k = 128, hiding the request from the picked heads lowers the goal-dependent tokens more than hiding it
from 128 random heads (one-sided exact sign test over tasks with goal-dependent tokens, p <= 0.05). Reported: the dose
curve (all k, all three outcomes), the share of the full request-cut damage, and the irrelevant remark hidden from its own
top 128 heads (control: should barely move goal-dependent tokens).
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4h.json"))
S = json.load(open(REPO / "runs/standing_signal/goal4s_out/goal4s.json"))
P = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))}
SRC = hashlib.sha256((HERE / "goal4h_src.py").read_bytes()).hexdigest()
CONDS = ["clean", "req_mask"] + [f"{a}_top{k}" for k in (8, 32, 128, 512) for a in ("req", "rand")] + ["irr_top128"]
keys = sorted(S["items"])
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


masks = {}
for k in keys:
    cl = np.array(P[k]["classes"]); ok = (cl == 1) | (cl == 3); ok[0] = False
    t = lambda c: np.array(S["items"][k][c]["tok"])
    dr, df, di = t("req_mask") - t("clean"), t("fact_mask") - t("clean"), t("irr_mask") - t("clean")
    cmd = cl == 1; cmd[0] = False; rep = cl == 3
    masks[k] = dict(goal=ok & (dr <= -0.5) & (np.abs(df) < 0.1) & (np.abs(di) < 0.1), reply=rep, commands=cmd)


def change(c, what):
    out = []
    for k in keys:
        m = masks[k][what]
        out.append((np.array(R["items"][k][c]) - np.array(R["items"][k]["clean"]))[m].mean() if m.any() else np.nan)
    return np.array(out)


for what in ("goal", "reply", "commands"):
    have = ~np.isnan(change("req_mask", what))
    full = change("req_mask", what)[have]
    print(f"\n== {what} tokens ({int(have.sum())} tasks): request hidden from all heads {boot(full)}")
    for k in (8, 32, 128, 512):
        a, b = change(f"req_top{k}", what)[have], change(f"rand_top{k}", what)[have]
        t = sign_test(b, a)
        print(f"  k={k:3d}: picked {boot(a)} | random {boot(b)} | picked lower in {t[0]} vs {t[1]} tasks, p {t[2]:.4f} | "
              f"share of the full damage {a.sum() / full.sum():+.2f} (random {b.sum() / full.sum():+.2f})")
    print(f"  control, irrelevant remark hidden from its own top 128 heads: {boot(change('irr_top128', what)[have])}")
have = ~np.isnan(change("req_mask", "goal"))
a, b = change("req_top128", "goal")[have], change("rand_top128", "goal")[have]
t = sign_test(b, a)
print(f"\nH2 VERDICT (top 128 request-reading heads matter more than 128 random heads, goal-dependent tokens): "
      f"{'PASS' if t[2] <= 0.05 else 'NOT SHOWN'} ({t[0]}-{t[1]}, p {t[2]:.4f})")
