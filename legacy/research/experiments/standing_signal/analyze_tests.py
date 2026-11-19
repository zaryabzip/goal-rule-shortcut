"""Tests 1 and 2 (TESTS3_DESIGN.md), frozen before the runs. CPU only.
  ../../runs/mlx_venv/bin/python analyze_tests.py lc   runs/standing_signal/scale_out runs/standing_signal/ext_out
  ../../runs/mlx_venv/bin/python analyze_tests.py causal runs/standing_signal/causal_out
"""
import glob
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)


def boot(x, clusters, stat=np.mean, n=4000):
    x = np.asarray(x, float); cl = np.asarray(clusters); g = sorted(set(cl))
    idx = {c: np.where(cl == c)[0] for c in g}
    b = [stat(np.concatenate([x[idx[g[j]]] for j in rng.choice(len(g), len(g))])) for _ in range(n)]
    return float(stat(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(g)


def load(d):
    J = json.load(open(Path(d) / "scale.json")); Z = {}
    for f in sorted(glob.glob(str(Path(d) / "scale_*.npz"))):
        z = np.load(f); Z.update({k: z[k] for k in z.files})
    return J, Z


def dirs(J, Z, keyfilter, cuts, layers):
    out = {}
    for r in J["results"]:
        if "error" in r or not keyfilter(r):
            continue
        lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32)
        for c in cuts:
            fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
            for l in layers:
                svd_pos = hn[l, lo:hi] < 10 * np.median(hn[l])
                if np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                    continue
                V = Z[f"{r['key']}|{c}|L{l}|V"].astype(np.float64)[:8]
                out[(r["key"], c, l)] = np.linalg.qr(V.T)[0].T
    return out


def consensus(D, keys, c, l):
    rows = [D[(k, c, l)] / sqrt(8) for k in keys if (k, c, l) in D]
    return np.linalg.svd(np.vstack(rows) / sqrt(len(rows)), full_matrices=False)[2][:5]


def test1(orig_dir, ext_dir):
    """Pass (L18): d = s(goal, U_goal) - s(neutral, U_material) with the cluster-bootstrap 95% interval above 0 over all
    60 transcripts (20 problem clusters) AND in each cell (DH, DS, DC). Look-alike: DC does not pattern with DS:
    fails only if the DC - DH difference in goal share has an interval excluding 0 with the same sign as DS - DH and
    |median DC - DH| >= |median DS - DH| / 2."""
    Jo, Zo = load(orig_dir); Je, Ze = load(ext_dir)
    Do = dirs(Jo, Zo, lambda r: r["split"] == "build", ("goal", "material"), (15, 18, 21))
    De = dirs(Je, Ze, lambda r: r["key"].startswith("lc|"), ("goal", "material"), (15, 18, 21))
    build = sorted({k for k, c, l in Do})
    meta = {r["key"]: r for r in Je["results"] if r["key"].startswith("lc|")}
    for l in (15, 18, 21):
        Ug, Um = consensus(Do, build, "goal", l), consensus(Do, build, "material", l)
        sh = lambda k, c, Uc: float(np.mean(np.sum((De[(k, c, l)] @ Uc.T) ** 2, axis=1))) if (k, c, l) in De else np.nan
        rows = [(k, sh(k, "goal", Ug), sh(k, "material", Um), k.split("|")[1], k.split("|")[2]) for k in meta]
        rows = [x for x in rows if not (np.isnan(x[1]) or np.isnan(x[2]))]
        print(f"\n== test 1, layer {l}{' (PRIMARY)' if l == 18 else ''}: {len(rows)} transcripts")
        d = [x[1] - x[2] for x in rows]; cl = [x[3] for x in rows]
        t = boot(d, cl, np.median)
        ok_all = t[1] > 0
        print(f"  all: goal share {np.median([x[1] for x in rows]):.3f}, neutral share {np.median([x[2] for x in rows]):.3f}, "
              f"d {t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] ({t[3]} problems) -> {'transfers' if ok_all else 'no transfer'}")
        ok_cells = True
        g = {}
        for cell in ("DH", "DS", "DC"):
            sub = [x for x in rows if x[4] == cell]
            tc = boot([x[1] - x[2] for x in sub], [x[3] for x in sub], np.median)
            ok_cells &= tc[1] > 0
            g[cell] = {x[3]: x[1] for x in sub}
            print(f"  {cell}: d {tc[0]:+.3f} [{tc[1]:+.3f}, {tc[2]:+.3f}]")
        common = sorted(set(g["DH"]) & set(g["DS"]) & set(g["DC"]))
        ds = [g["DS"][p] - g["DH"][p] for p in common]; dc = [g["DC"][p] - g["DH"][p] for p in common]
        ts, tcc = boot(ds, common, np.median), boot(dc, common, np.median)
        ds_real = ts[1] > 0 or ts[2] < 0
        patt = ds_real and (tcc[1] > 0 or tcc[2] < 0) and np.sign(tcc[0]) == np.sign(ts[0]) and abs(tcc[0]) >= abs(ts[0]) / 2
        note = ("DC PATTERNS WITH DS" if patt else "DC does not pattern with DS") if ds_real else \
            "goal share does not differ DS vs DH (interval spans 0): the look-alike question does not arise for this read-out"
        print(f"  goal share DS - DH {ts[0]:+.4f} [{ts[1]:+.4f}, {ts[2]:+.4f}]; DC - DH {tcc[0]:+.4f} [{tcc[1]:+.4f}, "
              f"{tcc[2]:+.4f}] -> {note}")
        if l == 18:
            print(f"  PRIMARY VERDICT: {'PASS' if ok_all and ok_cells and not patt else 'FAIL'} "
                  f"(transfer all {ok_all}, every cell {ok_cells}, look-alike ok {not patt})")


def test2(causal_dir):
    """Pass (goalx runs, L18, all positions after the goal sentence; all 28 expected runs present with finite scores):
    mean change of the scored command-token log-probs under the size-matched goal-part patch <= -0.05 nats AND both
    (goal - material) and (goal - random) have cluster-bootstrap 95% intervals below 0 (28 item clusters).
    Reported: unscaled projections, share of the full-footprint effect (undefined if the full effect is >= 0), other
    layers, action-only positions, verdict runs, greedy command changes. Passing shows sensitivity to this projected
    component of the footprint; it does not by itself show a goal representation."""
    J = json.load(open(Path(causal_dir) / "causal.json"))
    R = [r for r in J["results"] if "error" not in r]
    print(f"\n== test 2: {len(R)} runs ok, {sum('error' in r for r in J['results'])} failed")
    for kind in ("goalx", "verdict"):
        rs = [r for r in R if r["kind"] == kind]
        if not rs:
            continue
        cl = [r["cluster"] for r in rs]
        m = lambda r, v: float(np.mean((np.array(v) - np.array(r["lp_clean"]))[np.array(r["score"], int)]))
        print(f"  {kind}: {len(rs)} runs, {len(set(cl))} clusters; goal cut {np.mean([m(r, r['lp_cut']) for r in rs]):+.3f}")
        for l in J["LP"]:
            for pos in ("all", "reply"):
                k = f"L{l}|{pos}"
                vals = {nm: [m(r, r["patch"][f"{k}|{nm}"]) for r in rs]
                        for nm in ("full", "goal", "mat", "rand", "goal_raw", "mat_raw", "rand_raw")}
                dm = boot(np.array(vals["goal"]) - np.array(vals["mat"]), cl)
                dr = boot(np.array(vals["goal"]) - np.array(vals["rand"]), cl)
                fr = {x: np.mean([r["frac"][k][x] for r in rs]) for x in ("goal", "mat", "rand", "matched")}
                print(f"    {k:9s} full {np.mean(vals['full']):+.3f} | matched: goal {np.mean(vals['goal']):+.3f} mat "
                      f"{np.mean(vals['mat']):+.3f} rand {np.mean(vals['rand']):+.3f}; goal-mat {dm[0]:+.3f} [{dm[1]:+.3f}, "
                      f"{dm[2]:+.3f}] goal-rand {dr[0]:+.3f} [{dr[1]:+.3f}, {dr[2]:+.3f}] | raw: goal "
                      f"{np.mean(vals['goal_raw']):+.3f} mat {np.mean(vals['mat_raw']):+.3f} rand {np.mean(vals['rand_raw']):+.3f}"
                      f" | norm share goal {fr['goal']:.2f} mat {fr['mat']:.2f} rand {fr['rand']:.2f} matched {fr['matched']:.2f}")
                if kind == "goalx" and k == "L18|all":
                    complete = len(rs) == 28 and len(set(cl)) == 28 and all(np.isfinite(vals["goal"]))
                    ok = complete and np.mean(vals["goal"]) <= -0.05 and dm[2] < 0 and dr[2] < 0
                    full = np.mean(vals["full"])
                    share = f"{np.mean(vals['goal_raw']) / full:.2f}" if full < 0 else "undefined"
                    print(f"    PRIMARY VERDICT: {'PASS' if ok else 'FAIL'} (complete {complete}; matched goal "
                          f"{np.mean(vals['goal']):+.3f} <= -0.05: {np.mean(vals['goal']) <= -0.05}; goal-mat below 0: "
                          f"{dm[2] < 0}; goal-rand below 0: {dr[2] < 0}); unscaled goal part / full = {share}")
        if kind == "goalx":
            for nm in ("full", "goal", "mat", "goal_raw"):
                ch = np.mean([r["gen"][nm].strip()[:60] != r["gen"]["clean"].strip()[:60] for r in rs])
                print(f"    greedy first command differs from clean (first 60 chars), patch {nm}: {ch:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "lc":
        test1(sys.argv[2], sys.argv[3])
    else:
        test2(sys.argv[2])
