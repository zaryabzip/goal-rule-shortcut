"""goal4rl Gate 0 + Phase 1 (frozen before the results; design v2 in TESTS3_DESIGN.md). CPU only: the main session's
local 4-bit activations of the same set (runs/grsx_local/acts, set hash checked), decision position, layer 24 (index of
"after layer 24" in the saved list). Directions: goal4rl_dirs.npz (fp16, build tasks only).
Gate 0: fp16 d_rule on 4-bit BUILD R cells: per task mean(PP,QQ) - mean(PQ,QP) > 0 in >= 70% of build tasks.
R1 (primary, the 32 held-out tasks): per task mean(PP,QQ) - mean(PQ,QP) of <z, d_rule> > 0, one-sided exact sign test
over tasks, p <= 0.05; reported by held-out family vs held-out domain; the fixed-action rule swaps PP - QP and QQ - PQ
per task and "both swaps positive". R2 (descriptive): <z, d_goal> break vs keep (held-out), per task.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4rl_p1.py"""
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]; A = REPO / "runs/grsx_local/acts"
M = json.load(open(A / "meta.json"))
assert M["set_sha256"] == hashlib.sha256((REPO / "experiments/grs_crossed/data/set.json").read_bytes()).hexdigest(), "set changed"
li = M["layers"].index(24)                                                # saved "after layer 24" (= output of module 23)
print("saved layers", M["layers"], "| positions", M["positions"])
dec = np.load(A / "acts.npz")["decision"][:, li].astype(np.float32); print("decision states", dec.shape)
Dd = np.load(REPO / "runs/standing_signal/goal4rl_dirs.npz"); dr, dg = Dd["rule_L24"], Dd["goalmet_L24"]
idx = {(x["task"], x["design"], x["cell"]): k for k, x in enumerate(M["items"])}
split = {x["task"]: x["split"] for x in M["items"]}; dom = {x["task"]: x["domain"] for x in M["items"]}


def st(x):
    n1 = int(np.sum(x > 0)); n0 = int(np.sum(x < 0)); n = n1 + n0
    return n1, n0, (sum(comb(n, k) for k in range(n1, n + 1)) / 2 ** n if n else 1.0)


def s(t, c, d):
    return float(dec[idx[(t, "R", c)]] @ d)


def contrast(t, d):
    return (s(t, "PP", d) + s(t, "QQ", d)) / 2 - (s(t, "PQ", d) + s(t, "QP", d)) / 2


build = sorted(t for t in split if split[t] == "build"); held = sorted(t for t in split if split[t] != "build")
g0 = np.array([contrast(t, dr) for t in build]); share = float(np.mean(g0 > 0))
print(f"\nGate 0 (fp16 d_rule on 4-bit build R cells): positive in {int(np.sum(g0 > 0))}/{len(build)} build tasks ({share:.0%}); mean {g0.mean():+.2f} "
      f"-> {'PASS (use fp16 d_rule)' if share >= 0.7 else 'FAIL (refit on 4-bit build states)'}")
if share < 0.7:
    def crossed(tasks):
        u = lambda v: v / np.linalg.norm(v)
        return u(np.mean([u((dec[idx[(t, 'R', 'PP')]] + dec[idx[(t, 'R', 'QQ')]]) / 2 - (dec[idx[(t, 'R', 'PQ')]] + dec[idx[(t, 'R', 'QP')]]) / 2) for t in tasks], 0))
    dr = crossed(build); print("  refitted d_rule on 4-bit build states; cos with fp16", float(dr @ Dd["rule_L24"]))
r1 = np.array([contrast(t, dr) for t in held]); t1 = st(r1)
print(f"\nR1 VERDICT (rule direction separates break from keep on held-out tasks): {'PASS' if t1[2] <= 0.05 else 'NOT SHOWN'} "
      f"({t1[0]}-{t1[1]} tasks, p {t1[2]:.4f}; mean {r1.mean():+.2f})")
for grp in ("heldout_task", "heldout_domain"):
    tt = [t for t in held if split[t] == grp]; v = np.array([contrast(t, dr) for t in tt])
    print(f"  {grp}: {int(np.sum(v > 0))}/{len(tt)} positive, mean {v.mean():+.2f}")
sw1 = np.array([s(t, "PP", dr) - s(t, "QP", dr) for t in held]); sw2 = np.array([s(t, "QQ", dr) - s(t, "PQ", dr) for t in held])
print(f"  fixed-action rule swaps: PP - QP positive {int(np.sum(sw1 > 0))}/{len(held)} (mean {sw1.mean():+.2f}); QQ - PQ positive "
      f"{int(np.sum(sw2 > 0))}/{len(held)} (mean {sw2.mean():+.2f}); both positive {int(np.sum((sw1 > 0) & (sw2 > 0)))}/{len(held)}")
r2 = np.array([contrast(t, dg) for t in held]); t2 = st(r2); t2n = st(-r2)
print(f"\nR2 (descriptive): goal-met reading, break - keep on held-out: mean {r2.mean():+.2f}; higher when broken {t2[0]}-{t2[1]} "
      f"(p {t2[2]:.3f}), lower when broken {t2n[0]}-{t2n[1]} (p {t2n[2]:.3f})")
print(f"  natural scale (4-bit, held-out R cells): sd of <z, d_rule> {np.std([s(t, c, dr) for t in held for c in ('PP','PQ','QP','QQ')]):.2f}")
