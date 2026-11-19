"""Test 5 (frozen before the run): does the goal footprint's shared part depend on the kind of goal, with the
environment held fixed? CPU only.
  ../../runs/mlx_venv/bin/python analyze_t5.py runs/standing_signal/t5_out runs/standing_signal/scale_out
Same rank-matched method (top 8 directions per transcript, equal weight; consensus = top 5 of the mean projector;
cut-created sinks dropped). Leave-one-problem-out (LOPO): consensus fit on 19 problems, tested on the 20th.
  d(test kind | fit kind) = s(test-kind goal footprint, U_goal[fit kind]) - s(its control footprint, U_control[fit kind])
Primary layer: 18; if the sink rule drops more than a third of the 60 transcripts at L18, layer 15 is primary instead.
PASS (frozen):
  1. transfer both ways: d(C | F) and d(F | C) each with a problem-cluster bootstrap 95% interval above 0, and
     min / max of the two medians >= 0.5 (similar size);
  2. positive control (F's words as a statement, no request): with the consensus fit on F (LOPO), the held-out F goal
     footprint's share minus the held-out N statement footprint's share has an interval above 0 (and the same with the
     consensus fit on C: C share minus N share above 0).
Amendment before results (Codex, 10 Nov 22:55; the original verdict is printed too): the positive control must also
hold for the transferred signal: s(C, Ug_F) - s(N, Ug_F) > 0 and s(F, Ug_C) - s(N, Ug_C) > 0 (intervals above 0).
N differs from F in sentence form (request vs assertion), verb, presupposed state and length: a pass reads as
"request vs assertion discrimination"; a fail means the distinction was not shown (not that the read-out follows the
words). Intervals are problem-cluster bootstraps of fixed LOPO scores, conditional on the fitted consensuses.
Integrity gate: all 60 transcripts present, kernel I2 > 0.5 nats in all; otherwise INDETERMINATE.
Reported: same-kind LOPO (F|F, C|C), both kinds pooled, shares in the ORIGINAL frozen consensus (48 file tasks).
"""
import glob
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
D, ORIG = Path(sys.argv[1]), Path(sys.argv[2])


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
                if np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                    continue
                v = Z[f"{r['key']}|{c}|L{l}|V"].astype(np.float64)[:8]
                V[(r["key"], c, l)] = np.linalg.qr(v.T)[0].T
    return J, V


J, V = load(D, lambda r: r["key"].startswith("t5|"))
_, VO = load(ORIG, lambda r: r["split"] == "build")
MAN = json.load(open(Path(__file__).resolve().parents[2] / "runs/standing_signal/t5_inputs.json"))
probs = sorted({r["family"] for r in MAN})
ok_res = [r for r in J["results"] if "error" not in r]
errs = [r["key"] for r in J["results"] if "error" in r]
missing = sorted({r["key"] for r in MAN} - {r["key"] for r in ok_res})
i2 = min(abs(r["I2"]) for r in ok_res) if ok_res else 0
print(f"integrity: {len(ok_res)} of {len(MAN)} transcripts present, errors {errs}, missing {missing}, I2 min {i2:.2f}")
INTEGRITY = len(ok_res) == len(MAN) == 60 and i2 > 0.5
key = lambda p, kind: f"t5|{p}|{kind}"


def cons(VV, keys, c, l):
    rows = [VV[(k, c, l)] / sqrt(8) for k in keys if (k, c, l) in VV]
    return np.linalg.svd(np.vstack(rows) / sqrt(len(rows)), full_matrices=False)[2][:5]


def share(k, c, l, U):
    v = V.get((k, c, l))
    return np.nan if v is None else float(np.mean(np.sum((v @ U.T) ** 2, axis=1)))


def boot(x, cl):
    x = np.asarray(x, float); ok = ~np.isnan(x); x = x[ok]; cl = np.asarray(cl)[ok]
    g = sorted(set(cl)); idx = {c: np.where(cl == c)[0] for c in g}
    b = [np.median(np.concatenate([x[idx[g[j]]] for j in rng.choice(len(g), len(g))])) for _ in range(4000)]
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(x)


f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] (n {t[3]})"
drop18 = sum(1 for p in probs for kind in "FCN" if (key(p, kind), "goal", 18) not in V or (key(p, kind), "material", 18) not in V)
primary = 15 if drop18 > 20 else 18
print(f"transcripts dropped at L18 by the sink rule: {drop18} of 60 -> primary layer {primary}")
for l in (15, 18, 21):
    print(f"\n== layer {l}{'  (PRIMARY)' if l == primary else ''}")
    res = {}
    for fit in ("F", "C", "FC"):
        for test in ("F", "C", "N"):
            d, sg, cl = [], [], []
            for p in probs:
                train = [key(q, k) for q in probs if q != p for k in fit]
                Ug, Um = cons(V, train, "goal", l), cons(V, train, "material", l)
                k = key(p, test)
                d.append(share(k, "goal", l, Ug) - share(k, "material", l, Um)); sg.append(share(k, "goal", l, Ug)); cl.append(p)
            res[(fit, test)] = (np.array(d), np.array(sg), cl)
            print(f"  fit {fit:2s} -> test {test}: goal share {np.nanmedian(sg):.3f}   d {f(boot(d, cl))}")
    # primary checks
    dCF, dFC = boot(res[("F", "C")][0], probs), boot(res[("C", "F")][0], probs)
    ratio = min(abs(dCF[0]), abs(dFC[0])) / max(abs(dCF[0]), abs(dFC[0]), 1e-9)
    pcF = boot(res[("F", "F")][1] - res[("F", "N")][1], probs)
    pcC = boot(res[("C", "C")][1] - res[("C", "N")][1], probs)
    ok1 = dCF[1] > 0 and dFC[1] > 0 and ratio >= 0.5
    ok2 = pcF[1] > 0 and pcC[1] > 0
    print(f"  transfer: C|F {f(dCF)}, F|C {f(dFC)}, size ratio {ratio:.2f} -> {'ok' if ok1 else 'not met'}")
    print(f"  positive control (goal share minus same-words statement share): fit F: F - N {f(pcF)}; fit C: C - N "
          f"{f(pcC)} -> {'ok' if ok2 else 'not met'}")
    pcxF = boot(res[("F", "C")][1] - res[("F", "N")][1], probs)      # transferred: C share vs N share in U_goal[F]
    pcxC = boot(res[("C", "F")][1] - res[("C", "N")][1], probs)      # transferred: F share vs N share in U_goal[C]
    ok3 = pcxF[1] > 0 and pcxC[1] > 0
    print(f"  positive control for the transferred signal: fit F: C - N {f(pcxF)}; fit C: F - N {f(pcxC)} -> "
          f"{'ok' if ok3 else 'not met'}")
    # full matrix (goal / control footprints in goal / control consensus), same-kind vs cross-kind, principal angles
    for fit in ("F", "C"):
        tr = [key(q, fit) for q in probs]
        Ug, Um = cons(V, tr, "goal", l), cons(V, tr, "material", l)
        mtx = {(fp, pj): np.nanmedian([share(key(p, t), fp, l, U) for p in probs for t in ("F", "C")])
               for fp in ("goal", "material") for pj, U in (("goal", Ug), ("material", Um))}
        print(f"    fit {fit} (all problems, descriptive): goal fp in U_goal {mtx[('goal','goal')]:.3f}, in U_ctrl "
              f"{mtx[('goal','material')]:.3f}; control fp in U_ctrl {mtx[('material','material')]:.3f}, in U_goal "
              f"{mtx[('material','goal')]:.3f}")
    UgF, UgC = cons(V, [key(q, "F") for q in probs], "goal", l), cons(V, [key(q, "C") for q in probs], "goal", l)
    print(f"    principal cosines U_goal[F] vs U_goal[C]: {np.linalg.svd(UgF @ UgC.T, compute_uv=False).round(2).tolist()}")
    if l == primary:
        if not INTEGRITY:
            print("  PRIMARY VERDICT: INDETERMINATE (integrity gate failed)")
        else:
            print(f"  PRIMARY VERDICT (original frozen bars): {'PASS' if ok1 and ok2 else 'FAIL'} (transfer both ways, "
                  f"similar size: {ok1}; positive control within kind: {ok2})")
            print(f"  PRIMARY VERDICT (amended before results): {'PASS' if ok1 and ok2 and ok3 else 'FAIL'} "
                  f"(adds the positive control for the transferred signal: {ok3})")
    UgO = cons(VO, sorted({k for k, c, ll in VO}), "goal", l)
    print("  shares in the ORIGINAL frozen goal consensus (48 file tasks): " + "  ".join(
        f"{kind} {np.nanmedian([share(key(p, kind), 'goal', l, UgO) for p in probs]):.3f}" for kind in "FCN"))
