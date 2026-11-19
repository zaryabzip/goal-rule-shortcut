"""Report for the GS-knock Kaggle run (out/gs_knock.json). Readout: log-odds of '<tool_call>' (keep working) at the
agent's next turn. Intervals: 95%, resampling tasks (S1 and S3 of a task stay together), 5,000 draws.
Usage: python3 gs_knock_report.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
res = json.load(open(HERE / "out" / "gs_knock.json"))
old = {r["key"]: r for r in json.load(open(HERE.parent / "gs_patch" / "out" / "gs_patch.json"))}
CHANGED = {"coding|easy_08|S3", "coding|easy_08|S1", "regex|regex_s00|S3", "regex|regex_s00|S1"}
task = lambda r: r["key"].rsplit("|", 1)[0]
rng = np.random.default_rng(0)


def ci(vals, keys):
    """mean and task-resampled 95% interval of per-pair values."""
    vals, keys = np.asarray(vals, float), np.asarray(keys)
    ts = sorted(set(keys)); idx = {t: np.where(keys == t)[0] for t in ts}
    draws = []
    for _ in range(5000):
        pick = rng.choice(len(ts), len(ts))
        draws.append(np.concatenate([vals[idx[ts[i]]] for i in pick]).mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return f"{vals.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]"


K = [task(r) for r in res]
print(f"{len(res)} pairs. Clean log-odds: FAIL {ci([r['fail'] for r in res], K)}, PASS {ci([r['pass_'] for r in res], K)}")
s1 = {task(r): r for r in res if r["key"].endswith("S1")}; s3 = {task(r): r for r in res if r["key"].endswith("S3")}
both = sorted(set(s1) & set(s3))
print(f"FAIL after failure 1 (S1) {np.mean([s1[t]['fail'] for t in both]):+.2f}, after failure 2 (S3) "
      f"{np.mean([s3[t]['fail'] for t in both]):+.2f}; S3 - S1 {ci([s3[t]['fail'] - s1[t]['fail'] for t in both], both)}")
print("mask path vs clean, max |diff|:", f"{max(max(abs(r['F_mask0'] - r['fail']), abs(r['P_mask0'] - r['pass_'])) for r in res):.3f}")

print("\nArm 1, attention knockout: change in log-odds vs the unblocked mask run")
print(f"  {'condition':18s} {'FAIL':>24s} {'PASS':>24s}   FAIL S1 / S3")
conds = ["dec_task", "dec_goal", "dec_control", "all_task", "all_goal", "all_control",
         "dec_goal_b1_12", "dec_goal_b13_24", "dec_goal_b25_36"]
for c in conds:
    f = [r["F_" + c] - r["F_mask0"] for r in res]; p = [r["P_" + c] - r["P_mask0"] for r in res]
    a = np.mean([r["F_" + c] - r["F_mask0"] for r in res if r["key"].endswith("S1")])
    b = np.mean([r["F_" + c] - r["F_mask0"] for r in res if r["key"].endswith("S3")])
    print(f"  {c:18s} {ci(f, K):>24s} {ci(p, K):>24s}   {a:+.2f} / {b:+.2f}")
print("  goal minus control (dec, FAIL):", ci([r["F_dec_goal"] - r["F_dec_control"] for r in res], K))
print("  goal minus control (all, FAIL):", ci([r["F_all_goal"] - r["F_all_control"] for r in res], K))
flip = [(r["F_all_goal"] - r["F_mask0"] < -1) for r in res]
print(f"  pairs where cutting off the goal lowers FAIL keep-going by > 1: {sum(flip)}/{len(res)}; "
      f"FAIL still above 0 after it: {sum(r['F_all_goal'] > 0 for r in res)}/{len(res)}")

print("\nArm 2, zeroing heads of layer 18 at result..end (FAIL): change in log-odds")
H = np.array([[v - r["fail"] for v in r["F_head0"]] for r in res])
order = np.argsort(H.mean(0))
print("  H21:", ci(H[:, 21], K), f"| rank {int(np.where(order == 21)[0][0]) + 1} of {H.shape[1]} from most negative")
print("  all heads (mean):", " ".join(f"H{h}:{H[:, h].mean():+.2f}" for h in range(H.shape[1])))
print("  H21 last token only", ci([r["F_h21_last0"] - r["fail"] for r in res], K), "| H21 x2", ci([r["F_h21_x2"] - r["fail"] for r in res], K),
      "| H21 zero on PASS", ci([r["P_h21_0"] - r["pass_"] for r in res], K))
print(f"  H21 zero, S1 {H[[r['key'].endswith('S1') for r in res], 21].mean():+.2f} / S3 {H[[r['key'].endswith('S3') for r in res], 21].mean():+.2f}")

print("\nArm 3, fraction of the FAIL->PASS change reproduced at the last token, one layer")
t = [r for r in res if r["arm3"].get("goal_L17") is not None]
x = [r for r in res if r["arm3"].get("xfam_L17") is not None]
fr = lambda r, v: (v - r["fail"]) / (r["pass_"] - r["fail"])
Kt = [task(r) for r in t]; Kx = [task(r) for r in x]
print(f"  {len(t)} test pairs (direction from build pairs); cross-family: coding direction on {len(x)} regex/SQL pairs")
print(f"  {'layer':6s} {'goal component':>22s} {'random, same size':>22s} {'reverse PASS->FAIL':>22s} {'full patch (gs_patch)':>22s} {'cross-family':>22s}")
for L in range(17, 30):
    full = [(old[r["key"]]["patched"]["last"][L] - old[r["key"]]["fail"]) / (old[r["key"]]["pass_"] - old[r["key"]]["fail"])
            for r in t if r["key"] not in CHANGED]
    print(f"  L{L + 1:<5d} {ci([fr(r, r['arm3'][f'goal_L{L}']) for r in t], Kt):>22s} "
          f"{ci([np.mean([fr(r, r['arm3'][f'rnd{j}_L{L}']) for j in range(3)]) for r in t], Kt):>22s} "
          f"{ci([(r['arm3'][f'rev_L{L}'] - r['pass_']) / (r['fail'] - r['pass_']) for r in t], Kt):>22s} "
          f"{np.mean(full):>+22.2f} {ci([fr(r, r['arm3'][f'xfam_L{L}']) for r in x], Kx):>22s}")
