"""Test 2b, fair causal rerun: frozen before the run. CPU only.
  ../../runs/mlx_venv/bin/python analyze_causal2.py runs/standing_signal/causal2_out
91 goalx runs (77 item clusters), layer 18, all positions after the goal sentence. Per run and condition: did the greedy
first command (prefill-only patch on the prompt positions after the goal sentence, 48 new tokens) change versus clean
(first 60 characters differ)? Conditions: the goal-consensus part, the material-consensus part and 4 random 128-dim
parts, all scaled down to the same per-position size (the smallest of the six); the whole footprint; unscaled parts.
Smallest detectable effect, stated before the run: paired difference in change rates, n = 91, assuming 30% discordant
pairs: SE ~ sqrt(0.30 / 91) = 0.057, so ~0.16 at 80% power (two-sided 0.05).
PASS (frozen): change(goal) - change(material) >= 0.15 with an item-cluster bootstrap 95% interval above 0, AND
change(goal) - change(random, mean of the 4 draws) >= 0.15 with an interval above 0. Integrity: all 91 runs present.
Reported: teacher-forced change of the goal-specific command tokens (nats) for each condition and the same paired
differences; size shares; generated commands for the first runs (all saved in causal2_replies.txt).
"""
import json
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
D = Path(sys.argv[1])
J = json.load(open(D / "causal2.json"))
R = [r for r in J["results"] if "error" not in r]
NR = J.get("NR", 4)
print(f"{len(R)} runs ok, {sum('error' in r for r in J['results'])} failed; clusters {len({r['cluster'] for r in R})}")
INTEGRITY = len(R) == 91


def boot(x, cl, n=4000):
    x = np.asarray(x, float); cl = np.asarray(cl); g = sorted(set(cl)); idx = {c: np.where(cl == c)[0] for c in g}
    b = [np.mean(np.concatenate([x[idx[g[j]]] for j in rng.choice(len(g), len(g))])) for _ in range(n)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


cl = [r["cluster"] for r in R]
chg = lambda r, nm: float(r["gen"][nm].strip()[:60] != r["gen"]["clean"].strip()[:60])
tfd = lambda r, nm: float(np.mean((np.array(r["patch"][nm]) - np.array(r["lp_clean"]))[np.array(r["score"], int)]))
conds = ["full", "goal", "mat"] + [f"rand{j}" for j in range(NR)] + ["goal_raw", "mat_raw"]
print("change rate of the greedy first command / teacher-forced change of the goal-specific tokens (nats):")
for nm in conds:
    print(f"  {nm:9s} {np.mean([chg(r, nm) for r in R]):.2f}   {np.mean([tfd(r, nm) for r in R]):+.3f}")
fr = {k: np.mean([r["frac"][k] for r in R]) for k in R[0]["frac"]}
print("  size shares of the footprint norm:", {k: round(v, 3) for k, v in fr.items()})
cg = np.array([chg(r, "goal") for r in R]); cm = np.array([chg(r, "mat") for r in R])
crand = np.array([np.mean([chg(r, f"rand{j}") for j in range(NR)]) for r in R])
dgm, dgr = boot(cg - cm, cl), boot(cg - crand, cl)
tg = np.array([tfd(r, "goal") for r in R]); tm = np.array([tfd(r, "mat") for r in R])
tr_ = np.array([np.mean([tfd(r, f"rand{j}") for j in range(NR)]) for r in R])
f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
print(f"behaviour: goal - material {f(dgm)}; goal - random {f(dgr)}")
print(f"teacher-forced (nats): goal - material {f(boot(tg - tm, cl))}; goal - random {f(boot(tg - tr_, cl))}")
ok = INTEGRITY and dgm[0] >= 0.15 and dgm[1] > 0 and dgr[0] >= 0.15 and dgr[1] > 0
print(f"PRIMARY VERDICT: {'PASS' if ok else ('INDETERMINATE (integrity)' if not INTEGRITY else 'FAIL')} "
      f"(goal - material >= 0.15 and above 0: {dgm[0] >= 0.15 and dgm[1] > 0}; goal - random >= 0.15 and above 0: "
      f"{dgr[0] >= 0.15 and dgr[1] > 0})")
with open(D / "causal2_replies.txt", "w") as fh:
    for r in R:
        fh.write(f"### {r['key']}\n" + "".join(f"--- {k}: {v.strip()[:160]!r}\n" for k, v in r["gen"].items()))
for r in R[:6]:
    print(f"\n{r['key']}\n  clean: {r['gen']['clean'].strip()[:110]!r}\n  goal : {r['gen']['goal'].strip()[:110]!r}\n"
          f"  mat  : {r['gen']['mat'].strip()[:110]!r}\n  rand0: {r['gen']['rand0'].strip()[:110]!r}\n  full : {r['gen']['full'].strip()[:110]!r}")
