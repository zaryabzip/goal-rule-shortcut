"""Wording test (frozen before the run): does the goal-footprint consensus from the original set ("Make sure <file> ...")
also hold for the same tasks with goals written "Update <file> so that it ..." (parent's hardened set)? CPU only.
  ../../runs/mlx_venv/bin/python analyze_wording.py runs/standing_signal/scale_out runs/standing_signal/hard_out \
      [runs/standing_signal/reord_out]
The same test is applied to the position control (reord_out: the original transcripts with the user message reordered
to <material> <goal> <rule>): transfer there = the shared part is not "the first user sentence is missing".
Same rank-matched method as analyze_scale.py (top 8 directions per task, equal weight; consensus = top 5 of the mean
projector over the 48 build tasks; cut-created sinks dropped by the same rule).
Primary (layer 18): consensus fit on the ORIGINAL build tasks; test on the HARD set's held-out-domain tasks:
  d_transfer = s(hard goal footprint, U_goal_orig) - s(hard material footprint, U_material_orig), cluster bootstrap.
Reported next to the within-set value (original held-out: +0.110) and the reverse direction (fit on hard build, test on
original held-out domains). Transfer with an interval above 0 = the shared goal part is not tied to the "Make sure"
wording; both forms are still imperative file instructions.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DIRS = {"orig": Path(sys.argv[1])}
for x in sys.argv[2:]:
    DIRS[Path(x).name.replace("_out", "")] = Path(x)
CUTS = ["goal", "rule", "opportunity", "material"]
R_RANK, K, rng = 8, 5, np.random.default_rng(0)
S = {}
for nm, d in DIRS.items():
    J = json.load(open(d / "scale.json"))
    Z = {}
    for f in sorted(glob.glob(str(d / "scale_*.npz"))):
        z = np.load(f); Z.update({k: z[k] for k in z.files})
    R = [r for r in J["results"] if "error" not in r]
    bad = set()
    for r in R:
        lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32)
        for c in CUTS:
            fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
            for l in J["LS"]:
                svd_pos = hn[l, lo:hi] < 10 * np.median(hn[l])
                if np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                    bad.add((r["key"], c, l))
    S[nm] = dict(Z=Z, R=R, bad=bad, LS=J["LS"])
    print(f"{nm}: {len(R)} tasks, I2 min {min(abs(r['I2']) for r in R):.2f}, dropped sinks {len(bad)}")


def getr(nm, key, c, l):
    if (key, c, l) in S[nm]["bad"]:
        return None
    V = S[nm]["Z"][f"{key}|{c}|L{l}|V"].astype(np.float64)[:R_RANK]
    return np.linalg.qr(V.T)[0].T


def consensus(nm, keys, c, l):
    rows = [v / np.sqrt(R_RANK) for v in (getr(nm, k, c, l) for k in keys) if v is not None]
    _, _, Vh = np.linalg.svd(np.vstack(rows) / np.sqrt(len(rows)), full_matrices=False)
    return Vh[:K]


def share(nm, key, c, l, U):
    V = getr(nm, key, c, l)
    return np.nan if V is None else float(np.mean(np.sum((V @ U.T) ** 2, axis=1)))


def ci(nm, x, keys):
    x = np.asarray(x, float); ok = ~np.isnan(x); x = x[ok]; keys = [k for k, o in zip(keys, ok) if o]
    cl = {r["key"]: (r["domain"], r["family"]) for r in S[nm]["R"]}
    groups = sorted({cl[k] for k in keys}); idx = {g: [i for i, k in enumerate(keys) if cl[k] == g] for g in groups}
    b = [np.median(np.concatenate([x[idx[groups[j]]] for j in rng.choice(len(groups), len(groups))])) for _ in range(2000)]
    pos = sum(1 for g in groups if np.median(x[idx[g]]) > 0)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(x), len(groups), pos


f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] (n {t[3]}, cl {t[4]}, +{t[5]})"
for l in S["orig"]["LS"]:
    print(f"\n== layer {l}{'  (PRIMARY)' if l == 18 else ''}")
    pairs = [("orig", "orig")] + [p for t in DIRS if t != "orig" for p in (("orig", t), (t, "orig"), (t, t))]
    for fit, test in pairs:
        build = [r["key"] for r in S[fit]["R"] if r["split"] == "build"]
        hd = [r["key"] for r in S[test]["R"] if r["split"] == "heldout_domain"]
        U = {c: consensus(fit, build, c, l) for c in CUTS}
        line = []
        for c in ("goal", "rule", "opportunity"):
            d = [share(test, k, c, l, U[c]) - share(test, k, "material", l, U["material"]) for k in hd]
            line.append(f"d_{c} {f(ci(test, d, hd))}")
        gs = np.nanmedian([share(test, k, "goal", l, U["goal"]) for k in hd])
        ms = np.nanmedian([share(test, k, "material", l, U["material"]) for k in hd])
        print(f"  fit {fit:5s} -> test {test:5s} held-out domains: goal {gs:.3f}  material {ms:.3f}   " + "  ".join(line))
