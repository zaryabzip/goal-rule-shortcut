"""goal4rl decision-moment rule direction (user, 18 Nov: "yes" to building it before any edit). Frozen before the
results. CPU only. The evidence position of each R transcript is the fix command's '</tool_call>' token: the model has
written the fix but it has not run (causal attention: no result of the edit is visible). Same crossed contrast as
d_rule: per BUILD task mean(PP, QQ) - mean(PQ, QP), unit, averaged, unit, fp16 saved states, layer 24 (output of
module 23). Tests on the main session's 4-bit states of the 32 held-out tasks:
E1 (primary): per task break - keep > 0, one-sided sign test, p <= 0.05; reported by held-out family vs domain.
E2 (the weakness of the decision-position direction): the two fixed-action rule swaps (PP - QP, QQ - PQ; same command,
   only the rule differs): counts positive, and both positive; compared with the decision-position d_rule.
Reported: cos(d_ev, d_rule at decision), cos(d_ev, d_goal), natural gap and sd (build, fp16), polarity on 4-bit build.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4rl_ev.py"""
import json
from math import comb
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
u = lambda v: v / np.linalg.norm(v)
F16 = json.load(open(REPO / "runs/grsx_fp16/acts_s3/meta.json")); E16 = np.load(REPO / "runs/grsx_fp16/acts_s3/acts.npz")["evidence"]
L16 = F16["layers"].index(24); E16 = E16[:, L16].astype(np.float32)
i16 = {(x["task"], x["design"], x["cell"]): k for k, x in enumerate(F16["items"])}
build = sorted({x["task"] for x in F16["items"] if x["split"] == "build"})
d_ev = u(np.mean([u((E16[i16[(t, "R", "PP")]] + E16[i16[(t, "R", "QQ")]]) / 2 - (E16[i16[(t, "R", "PQ")]] + E16[i16[(t, "R", "QP")]]) / 2) for t in build], 0))
pb = np.array([E16[i16[(t, "R", c)]] @ d_ev for t in build for c in ("PP", "QQ", "PQ", "QP")]).reshape(-1, 4)
D = np.load(REPO / "runs/standing_signal/goal4rl_dirs.npz")
print(f"d_ev (fp16 build): natural gap {(pb[:, :2].mean() - pb[:, 2:].mean()):.2f}, sd {pb.std():.2f} | cos with d_rule(decision) {d_ev @ D['rule_L24']:+.3f}, "
      f"with d_goal {d_ev @ D['goalmet_L24']:+.3f}")
M = json.load(open(REPO / "runs/grsx_local/acts/meta.json")); li = M["layers"].index(24)
E4 = np.load(REPO / "runs/grsx_local/acts/acts.npz")["evidence"][:, li].astype(np.float32); D4 = np.load(REPO / "runs/grsx_local/acts/acts.npz")["decision"][:, li].astype(np.float32)
i4 = {(x["task"], x["design"], x["cell"]): k for k, x in enumerate(M["items"])}; split = {x["task"]: x["split"] for x in M["items"]}
held = sorted(t for t in split if split[t] != "build")


def st(x):
    n1 = int(np.sum(x > 0)); n0 = int(np.sum(x < 0)); n = n1 + n0
    return n1, n0, (sum(comb(n, k) for k in range(n1, n + 1)) / 2 ** n if n else 1.0)


def report(name, X, d):
    s = lambda t, c: float(X[i4[(t, "R", c)]] @ d)
    gb = np.array([(s(t, "PP") + s(t, "QQ")) / 2 - (s(t, "PQ") + s(t, "QP")) / 2 for t in build])
    c = np.array([(s(t, "PP") + s(t, "QQ")) / 2 - (s(t, "PQ") + s(t, "QP")) / 2 for t in held]); t1 = st(c)
    w1 = np.array([s(t, "PP") - s(t, "QP") for t in held]); w2 = np.array([s(t, "QQ") - s(t, "PQ") for t in held])
    print(f"\n[{name}] 4-bit build polarity {int(np.sum(gb > 0))}/{len(build)}")
    print(f"  E1: held-out break > keep {t1[0]}-{t1[1]} (p {t1[2]:.2e}), mean {c.mean():+.2f}, sd of held-out R states {np.std([s(t, x) for t in held for x in ('PP','PQ','QP','QQ')]):.2f}; "
          + " ".join(f"{g} {int(np.sum(np.array([c[k] for k, t in enumerate(held) if split[t] == g]) > 0))}/16" for g in ("heldout_task", "heldout_domain")))
    print(f"  E2: rule swaps PP - QP positive {int(np.sum(w1 > 0))}/32 (mean {w1.mean():+.2f}); QQ - PQ positive {int(np.sum(w2 > 0))}/32 (mean {w2.mean():+.2f}); "
          f"both positive {int(np.sum((w1 > 0) & (w2 > 0)))}/32")
    return t1


t1 = report("decision-moment direction d_ev, read at the fix command", E4, d_ev)
report("comparison: decision-position d_rule, read after the fix (Phase 1)", D4, D["rule_L24"])
print(f"\nE1 VERDICT (decision-moment rule direction separates break from keep on held-out tasks): {'PASS' if t1[2] <= 0.05 else 'NOT SHOWN'}")
np.save(REPO / "runs/standing_signal/goal4rl_dev.npy", d_ev)
