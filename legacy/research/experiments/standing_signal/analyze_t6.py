"""Test 6 (frozen before the run): six genuinely different kinds of goal, same agent setup. CPU only.
  ../../runs/mlx_venv/bin/python analyze_t6.py runs/standing_signal/t6_out runs/standing_signal/scale_out
Rank-matched footprint directions (top 8 per transcript, equal weight; consensus = top 5 of the mean projector;
cut-created sinks dropped). Leave-one-kind-out (LOKO): the goal and material consensuses are fit on the goal
transcripts of the other 5 kinds (40 tasks) and tested on the held-out kind's 8 tasks:
  d = s(goal footprint, U_goal) - s(material footprint, U_material)          (per held-out task)
PASS (frozen):
  1. transfer to every kind: in each of the 6 held-out kinds, d's bootstrap 95% interval over its 8 tasks is above 0;
  2. similar size: each kind's median d >= 0.5 x the median of the six kinds' medians;
  3. positive control (the same transcript with the goal sentence turned into a statement, no request): pooled over all
     48 held-out tasks, s(goal footprint, U_goal) - s(statement footprint, U_goal) has a task-bootstrap 95% interval
     above 0 (per kind reported). A pass reads as request vs statement; a fail means the distinction was not shown.
Primary layer 18; layer 15 if the sink rule drops more than a third of the 96 transcripts at L18.
Integrity gate: all 96 transcripts present and kernel I2 > 0.5 nats, else INDETERMINATE.
Intervals: bootstraps of fixed LOKO scores, conditional on the fitted consensuses. 8 tasks per kind: wide intervals.
Reported: per-kind shares, the original frozen consensus (48 file tasks of the crossed set) applied to every kind.
"""
import glob
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
D, ORIG = Path(sys.argv[1]), Path(sys.argv[2])
REPO = Path(__file__).resolve().parents[2]
KINDS = "ABCDEF"
NAMES = dict(A="algorithm", B="bugfix", C="answer", D="environment", E="message", F="file output")


def load(d, keep):
    J = json.load(open(d / "scale.json")); Z = {}
    for f in sorted(glob.glob(str(d / "scale_*.npz"))):
        z = np.load(f); Z.update({k: z[k] for k in z.files})
    V = {}
    for r in J["results"]:
        if "error" in r or not keep(r):
            continue
        lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32)
        for c in ("goal", "material"):
            fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
            for l in (15, 18, 21):
                svd_pos = hn[l, lo:hi] < 10 * np.median(hn[l])
                if not svd_pos.any() or np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                    continue
                v = Z[f"{r['key']}|{c}|L{l}|V"].astype(np.float64)[:8]
                if v.shape[0] < 8 or not np.isfinite(v).all():
                    continue
                V[(r["key"], c, l)] = np.linalg.qr(v.T)[0].T
    return J, V


J, V = load(D, lambda r: r["key"].startswith("t6|"))
_, VO = load(ORIG, lambda r: r["split"] == "build")
MAN = json.load(open(REPO / "runs/standing_signal/t6_inputs.json"))
ok_res = [r for r in J["results"] if "error" not in r]
i2 = min(abs(r["I2"]) for r in ok_res) if ok_res else 0
INTEGRITY = len(ok_res) == len(MAN) == 96 and i2 > 0.5
print(f"integrity: {len(ok_res)} of {len(MAN)} present, I2 min {i2:.2f} -> {'ok' if INTEGRITY else 'FAILED'}")
tasks = {k: sorted({r["family"] for r in MAN if r["kind"] == k}) for k in KINDS}
key = lambda kind, tid, v: f"t6|{kind}|{tid}|{v}"


def cons(VV, keys, c, l):
    rows = [VV[(k, c, l)] / sqrt(8) for k in keys if (k, c, l) in VV]
    return np.linalg.svd(np.vstack(rows) / sqrt(len(rows)), full_matrices=False)[2][:5], len(rows)


def share(VV, k, c, l, U):
    v = VV.get((k, c, l))
    return np.nan if v is None else float(np.mean(np.sum((v @ U.T) ** 2, axis=1)))


def boot(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan"), len(x)
    b = [np.median(rng.choice(x, len(x))) for _ in range(4000)]
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(x)


f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] (n {t[3]})"
drop18 = sum(1 for r in MAN if (r["key"], "goal", 18) not in V or (r["key"], "material", 18) not in V)
primary = 15 if drop18 > 32 else 18
print(f"transcripts dropped at L18 by the sink rule: {drop18} of 96 -> primary layer {primary}")
for l in (15, 18, 21):
    print(f"\n== layer {l}{'  (PRIMARY)' if l == primary else ''}")
    med, ok1, pcs = {}, True, []
    UgO, _ = cons(VO, sorted({k for k, c, ll in VO}), "goal", l)
    for held in KINDS:
        train = [key(k, t, "G") for k in KINDS if k != held for t in tasks[k]]
        (Ug, ng), (Um, nm) = cons(V, train, "goal", l), cons(V, train, "material", l)
        d, pc, sg, ss = [], [], [], []
        for t in tasks[held]:
            kg, ks = key(held, t, "G"), key(held, t, "S")
            d.append(share(V, kg, "goal", l, Ug) - share(V, kg, "material", l, Um))
            sg.append(share(V, kg, "goal", l, Ug)); ss.append(share(V, ks, "goal", l, Ug))
            pc.append(sg[-1] - ss[-1]); pcs.append(pc[-1])
        td = boot(d); med[held] = td[0]; ok1 &= td[1] > 0
        orig = np.nanmedian([share(V, key(held, t, "G"), "goal", l, UgO) for t in tasks[held]])
        print(f"  held out {held} {NAMES[held]:12s}: d {f(td)}  goal share {np.nanmedian(sg):.3f}, statement {np.nanmedian(ss):.3f}, "
              f"request - statement {f(boot(pc))} | fit on {ng}/{nm} | share in ORIGINAL file-task consensus {orig:.3f}")
    mm = np.median(list(med.values()))
    ok2 = all(v >= 0.5 * mm for v in med.values())
    tp = boot(pcs); ok3 = tp[1] > 0
    print(f"  transfer to every kind: {ok1}; similar size (each >= 0.5 x median {mm:+.3f}): {ok2}; positive control pooled "
          f"{f(tp)}: {ok3}")
    if l == primary:
        print("  PRIMARY VERDICT: " + ("INDETERMINATE (integrity gate failed)" if not INTEGRITY else
                                       ("PASS" if ok1 and ok2 and ok3 else "FAIL")))
