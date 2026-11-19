"""Retrieval trigger (goal4t), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4t.py runs/standing_signal/goal4t_out
T1 (the trigger is used): removing the request trigger (fit on the other four domains) from the normed attention input in
   the agent's later work lowers goal-dependent tokens more than removing the irrelevant-remark trigger AND more than the
   same coefficient along a random direction (one-sided sign tests over tasks, each p <= 0.05).
T2 (it works by stopping the look-up): the 23 heads' attention on the request from the decision tokens drops more with
   the request trigger removed than with either control (same tests).
Reported: how well the trigger carries over (held-out domain vs the others), its cosine with the irrelevant trigger, reply
and command tokens, share of the full request cut.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4t.json")); S = json.load(open(REPO / "runs/standing_signal/goal4s_out/goal4s.json"))
P = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))}
SRC = hashlib.sha256((HERE / "goal4t_src.py").read_bytes()).hexdigest()
keys = sorted(S["items"])
if R.get("src_hash") != SRC or sorted(R["items"]) != keys:
    print("INVALID (source hash or items)"); sys.exit(0)
print("layers", R["layers"]); print("cos(request trigger, irrelevant trigger) by layer", {k: round(v, 2) for k, v in R["cos_trigger"].items()})
print("held-out domain's mean gradient vs the other four's trigger (cosine) by layer", {k: round(v, 2) for k, v in R["consistency"].items()})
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
    return np.array([(np.array(R["items"][k][c]["tok"]) - np.array(R["items"][k]["clean"]["tok"]))[M[k][what]].mean() if M[k][what].any() else np.nan for k in keys])


for what in ("goal", "reply", "commands"):
    hv = ~np.isnan(ch("req_mask", what)); full = ch("req_mask", what)[hv]
    print(f"\n== {what} tokens ({int(hv.sum())} tasks): request hidden {boot(full)}")
    for c in ("trig_goal", "trig_neutral", "trig_rand"):
        x = ch(c, what)[hv]; print(f"  {c:13s} {boot(x)}  share of the full cut {x.sum() / full.sum():+.2f}")
att = {c: np.array([R["items"][k][c]["att"] for k in keys]) for c in ("att_clean", "att_trig_goal", "att_trig_neutral", "att_trig_rand")}
print("\n== attention of the 23 heads on the request from decision tokens: " + "  ".join(f"{c} {att[c].mean():.4f}" for c in att))
hv = ~np.isnan(ch("req_mask", "goal"))
g, n_, r_ = (ch(c, "goal")[hv] for c in ("trig_goal", "trig_neutral", "trig_rand"))
t1a, t1b = st(n_, g), st(r_, g)
print(f"\nT1 VERDICT (removing the request trigger hurts goal tokens more than controls): {'PASS' if t1a[2] <= 0.05 and t1b[2] <= 0.05 else 'NOT SHOWN'} "
      f"(vs irrelevant trigger {t1a[0]}-{t1a[1]} p {t1a[2]:.4f}; vs random {t1b[0]}-{t1b[1]} p {t1b[2]:.4f})")
t2a, t2b = st(att["att_trig_neutral"], att["att_trig_goal"]), st(att["att_trig_rand"], att["att_trig_goal"])
print(f"T2 VERDICT (it stops the look-up): {'PASS' if t2a[2] <= 0.05 and t2b[2] <= 0.05 else 'NOT SHOWN'} "
      f"(vs irrelevant trigger {t2a[0]}-{t2a[1]} p {t2a[2]:.4f}; vs random {t2b[0]}-{t2b[1]} p {t2b[2]:.4f})")
