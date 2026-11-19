"""Test 3, rule null with power (parent's request, user-approved 10 Nov). CPU only. Frozen before the R-cell run.
  ../../runs/mlx_venv/bin/python analyze_rule.py <name>=<out_dir>[:<key prefix>] ...
  e.g. G=runs/standing_signal/scale_out G=runs/standing_signal/hard_out            (existing G AB cells: planning)
       R=runs/standing_signal/ext_out:rpp_orig| R=runs/standing_signal/ext_out:rpp_hard|   (new R PP cells: the test)
Method: rank-matched footprint directions (top 8 per task, equal weight), leave-one-domain-out over all 6 domains:
for each domain, consensus U_c (top 5 of the mean projector) fit on the tasks of the other 5 domains (both sets
pooled), tested on that domain's tasks. Per task d_c = s(c footprint, U_c) - s(material footprint, U_material), c = rule
or goal. Unit of analysis: (domain, family) cluster mean (variants and both sets together; 40 clusters).
Frozen numbers: equivalence bound X = 0.03 (about a quarter of the goal's held-out d at L18, +0.111). "No rule signal"
is claimed only if the 90% interval of the mean rule d lies inside (-X, +X) (two one-sided tests, alpha 0.05).
The smallest detectable effect (80% power, two-sided alpha 0.05) = 2.80 x SE of the cluster mean, from the same data.
Layer 18 primary; 15 and 21 reported. Cut-created sinks dropped as in analyze_scale.py.
"""
import glob
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

R_RANK, K, X = 8, 5, 0.03
T90 = {39: 1.685, 40: 1.684}
groups = {}
for arg in sys.argv[1:]:
    name, rest = arg.split("=", 1)
    d, _, prefix = rest.partition(":")
    groups.setdefault(name, []).append((Path(d), prefix))

TASKS = {}                              # (group, set tag, task key) -> dict(V by (cut, layer), domain, family)
for name, items in groups.items():
    for k_set, (d, prefix) in enumerate(items):
        J = json.load(open(d / "scale.json")); Z = {}
        for f in sorted(glob.glob(str(d / "scale_*.npz"))):
            z = np.load(f); Z.update({k: z[k] for k in z.files})
        for r in J["results"]:
            if "error" in r or not r["key"].startswith(prefix):
                continue
            lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32)
            V = {}
            for c in ("goal", "rule", "material"):
                fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
                for l in (15, 18, 21):
                    svd_pos = hn[l, lo:hi] < 10 * np.median(hn[l])
                    if np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                        continue                                  # cut-created sink: dropped
                    v = Z[f"{r['key']}|{c}|L{l}|V"].astype(np.float64)[:R_RANK]
                    V[(c, l)] = np.linalg.qr(v.T)[0].T
            TASKS[(name, k_set, r["key"])] = dict(V=V, domain=r["domain"], family=r["family"])


def consensus(keys, c, l):
    rows = [TASKS[k]["V"][(c, l)] / sqrt(R_RANK) for k in keys if (c, l) in TASKS[k]["V"]]
    _, _, Vh = np.linalg.svd(np.vstack(rows) / sqrt(len(rows)), full_matrices=False)
    return Vh[:K]


def share(k, c, l, U):
    V = TASKS[k]["V"].get((c, l))
    return np.nan if V is None else float(np.mean(np.sum((V @ U.T) ** 2, axis=1)))


for name in groups:
    keys = [k for k in TASKS if k[0] == name]
    doms = sorted({TASKS[k]["domain"] for k in keys})
    print(f"\n#### {name}: {len(keys)} transcripts, domains {doms}")
    for l in (15, 18, 21):
        per = {"rule": {}, "goal": {}}
        for dom in doms:
            fit = [k for k in keys if TASKS[k]["domain"] != dom]; test = [k for k in keys if TASKS[k]["domain"] == dom]
            U = {c: consensus(fit, c, l) for c in ("rule", "goal", "material")}
            for c in ("rule", "goal"):
                for k in test:
                    d = share(k, c, l, U[c]) - share(k, "material", l, U["material"])
                    if not np.isnan(d):
                        per[c].setdefault((TASKS[k]["domain"], TASKS[k]["family"]), []).append(d)
        line = []
        for c in ("rule", "goal"):
            m = np.array([np.mean(v) for v in per[c].values()]); n = len(m)
            se = m.std(ddof=1) / sqrt(n); t = T90.get(n - 1, 1.69)
            lo90, hi90 = m.mean() - t * se, m.mean() + t * se
            mde = 2.80 * se
            eq = lo90 > -X and hi90 < X
            verdict = "" if c == "goal" else (f" -> equivalence within +-{X}: {'YES' if eq else 'no'}; "
                                             f"interval above 0: {'YES' if lo90 > 0 else 'no'}")
            line.append(f"{c}: mean d {m.mean():+.4f}, 90% CI [{lo90:+.4f}, {hi90:+.4f}], clusters {n}, "
                        f"SD {m.std(ddof=1):.4f}, smallest detectable {mde:.4f}, clusters > 0: {int((m > 0).sum())}/{n}{verdict}")
        print(f"  L{l}{' (PRIMARY)' if l == 18 else ''}:\n    " + "\n    ".join(line))
        dm = {}
        for (dom, fam), v in per["rule"].items():
            dm.setdefault(dom, []).append(np.mean(v))
        print("    rule d by held-out domain: " + "  ".join(f"{k} {np.mean(v):+.3f}" for k, v in sorted(dm.items())))
