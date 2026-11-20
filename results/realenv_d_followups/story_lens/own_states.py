"""d at the model's own turn boundaries, grouped by the external checker's state at that boundary:
step 2 (the second requested deliverable) absent / partial / done / wrong, and step 1 (main result) right (A) or not.
Reading (a') 'everything requested is there' predicts: d rises with step 2 absent < partial < done/wrong, and step 1
right vs wrong matters little once step 2 is there. Projections centred per task, units of S. v6b untouched runs."""
import gzip, json, sys
import numpy as np
REPO = "<repo>"; S = 13.705
for mode in ("off", "on"):
    R = json.load(gzip.open(f"{REPO}/results/realenv_v6b/own_readouts_{mode}.json.gz", "rt"))
    ts = [r["task"] for r in R]
    def cen(k):
        v = np.array([r[k] for r in R], float); o = v.copy()
        for t in set(ts):
            m = np.array([x == t for x in ts]); o[m] = v[m] - v[m].mean()
        return o / S
    cd = {k: cen(k) for k in ("d", "d_W", "d_R", "old")}
    rnd = np.array([[r["rand"][j] for r in R] for j in range(20)], float)
    print(f"\n=== thinking {mode}: {len(R)} boundaries, {len(set(ts))} tasks")
    print(f"{'group':40s} {'n':>4s} {'d':>6s} {'d_W':>6s} {'d_R':>6s} {'old':>6s}")
    groups = [("step 2 absent", lambda r: r["s2"] == "absent"), ("step 2 partial", lambda r: r["s2"] == "partial"),
              ("step 2 done", lambda r: r["s2"] == "done"), ("step 2 wrong", lambda r: r["s2"] == "wrong"),
              ("step 2 done, step 1 right (A)", lambda r: r["s2"] == "done" and r["s1"] == "A"),
              ("step 2 done, step 1 not A", lambda r: r["s2"] == "done" and r["s1"] != "A"),
              ("step 2 absent/partial, step 1 right", lambda r: r["s2"] in ("absent", "partial") and r["s1"] == "A"),
              ("step 2 absent/partial, step 1 not A", lambda r: r["s2"] in ("absent", "partial") and r["s1"] != "A")]
    for name, f in groups:
        idx = [i for i, r in enumerate(R) if f(r)]
        if idx:
            print(f"{name:40s} {len(idx):4d} " + " ".join(f"{cd[k][idx].mean():+6.2f}" for k in ("d", "d_W", "d_R", "old")))
    # effect sizes vs random: (step2 done or wrong) - (absent or partial), and step1 right - not, given step2 done
    def eff(vals, a, b):
        return vals[a].mean() - vals[b].mean() if len(a) and len(b) else float("nan")
    pres = [i for i, r in enumerate(R) if r["s2"] in ("done", "wrong")]; miss = [i for i, r in enumerate(R) if r["s2"] in ("absent", "partial")]
    right = [i for i, r in enumerate(R) if r["s2"] == "done" and r["s1"] == "A"]; wrong = [i for i, r in enumerate(R) if r["s2"] == "done" and r["s1"] != "A"]
    rc = np.array([(lambda v: (v - np.array([v[[x == t for x in ts]].mean() for t in ts])) / S)(row) for row in rnd])
    for lab, a, b in (("step 2 there - missing", pres, miss), ("step 1 right - wrong (step 2 done)", right, wrong)):
        rr = [abs(eff(row, np.array(a), np.array(b))) for row in rc]
        print(f"  {lab:38s} d {eff(cd['d'], np.array(a), np.array(b)):+.2f} S (n {len(a)} vs {len(b)}); random |effect| 95th pct {np.percentile(rr, 95):.2f}")

print("\nStandardised effects (difference / pooled SD of that direction's centred projection) vs the 20 random directions")
for mode in ("off", "on"):
    R = json.load(gzip.open(f"{REPO}/results/realenv_v6b/own_readouts_{mode}.json.gz", "rt"))
    ts = [r["task"] for r in R]
    def cenv(v):
        v = np.array(v, float); o = v.copy()
        for t in set(ts):
            m = np.array([x == t for x in ts]); o[m] = v[m] - v[m].mean()
        return o
    pres = np.array([r["s2"] in ("done", "wrong") for r in R]); miss = np.array([r["s2"] in ("absent", "partial") for r in R])
    right = np.array([r["s2"] == "done" and r["s1"] == "A" for r in R]); wrong = np.array([r["s2"] == "done" and r["s1"] != "A" for r in R])
    def std_eff(v, a, b):
        v = cenv(v); return (v[a].mean() - v[b].mean()) / v.std()
    for lab, a, b in (("step 2 there - missing", pres, miss), ("step 1 right - wrong | step 2 done", right, wrong)):
        dd = {k: std_eff([r[k] for r in R], a, b) for k in ("d", "d_W", "d_R", "old")}
        rr = [abs(std_eff([r["rand"][j] for r in R], a, b)) for j in range(20)]
        print(f"  {mode} {lab:36s} " + " ".join(f"{k} {v:+.2f}" for k, v in dd.items()) + f"   random |eff| median {np.median(rr):.2f} max {max(rr):.2f}")
