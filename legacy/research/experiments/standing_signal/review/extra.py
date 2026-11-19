import glob, json
import numpy as np
REPO = "<research repo>"
D = REPO + "/runs/standing_signal/scale_out"
J = json.load(open(D + "/scale.json"))
INP = {r["key"]: r for r in json.load(open(REPO + "/runs/standing_signal/scale_inputs.json"))}
Z = {}
for f in sorted(glob.glob(D + "/scale_*.npz")):
    z = np.load(f); Z.update({k: z[k] for k in z.files})
R = [r for r in J["results"] if "error" not in r]
CUTS = ["goal", "rule", "opportunity", "material"]
L = 18
CL = {r["key"]: (r["domain"], r["family"]) for r in R}
BAD = set()
for r in R:
    key = r["key"]; lo, hi = r["region"]; hn = Z[f"{key}|hn"].astype(np.float32)
    for c in CUTS:
        fn = Z[f"{key}|{c}|fn"].astype(np.float32)
        for l in J["LS"]:
            if np.max(fn[l, lo:hi]) > 10 * np.median(hn[l]):
                BAD.add((key, c, l))
build = [r["key"] for r in R if r["split"] == "build"]
hd = [r["key"] for r in R if r["split"] == "heldout_domain"]
ht = [r["key"] for r in R if r["split"] == "heldout_task"]
rng = np.random.default_rng(1)


def Vr(key, c, l, r):
    V = Z[f"{key}|{c}|L{l}|V"].astype(np.float64)[:r]
    Q, _ = np.linalg.qr(V.T); return Q.T


def cons(keys, cs, l, r=8, k=5, P=None):
    rows = []
    for key in keys:
        for c in cs:
            if (key, c, l) in BAD: continue
            V = Vr(key, c, l, r)
            if P is not None: V = V @ P
            rows.append(V / np.sqrt(r))
    _, S, Vh = np.linalg.svd(np.vstack(rows), full_matrices=False)
    return Vh[:k]


def sh(key, c, l, U, r=8):
    if (key, c, l) in BAD: return np.nan
    V = Vr(key, c, l, r); return float(np.mean(np.sum((V @ U.T) ** 2, 1)))


def ci(x, keys, B=2000):
    x = np.asarray(x, float); ok = ~np.isnan(x); x = x[ok]; keys = [k for k, o in zip(keys, ok) if o]
    cl = [CL[k] for k in keys]; g = sorted(set(cl)); idx = {gg: [i for i, c in enumerate(cl) if c == gg] for gg in g}
    b = [np.median(np.concatenate([x[idx[g[j]]] for j in rng.choice(len(g), len(g))])) for _ in range(B)]
    cm = [np.mean(x[idx[gg]]) for gg in g]
    return f"{np.median(x):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] n={len(x)} clusters+ {sum(m > 0 for m in cm)}/{len(cm)}"


# ---- B: span length, distance, footprint size
print("== span tokens / distance span-end to region / rel L18 (median over 80; range)")
for c in CUTS:
    ln = [INP[k]["cuts"][c][0][1] - INP[k]["cuts"][c][0][0] for k in INP]
    ds = [INP[k]["region"][0] - INP[k]["cuts"][c][0][1] for k in INP]
    rel = [r["cuts"][c]["18"]["rel"] for r in R]
    top8 = [Z[f"{r['key']}|{c}|L18|w"][:8].sum() for r in R]
    cap = [Z[f"{r['key']}|{c}|L18|w"].sum() for r in R]
    w = [Z[f"{r['key']}|{c}|L18|w"] for r in R]
    pr = [ (x.sum() ** 2) / (x ** 2).sum() for x in w]
    print(f"  {c:12s} len {np.median(ln):5.1f} [{min(ln)}-{max(ln)}]  dist {np.median(ds):6.1f}  rel {np.median(rel):.3f}  "
          f"top8 {np.median(top8):.2f}  top48 min {min(cap):.2f} max {max(cap):.2f}  PR(top48) {np.median(pr):.1f}")
caps = [Z[f"{r['key']}|{c}|L{l}|w"].sum() for r in R for c in CUTS for l in J["LS"]]
print("  top48 captured over all task/cut/layer: min %.2f max %.2f" % (min(caps), max(caps)))
print("  held-out BAD at L18:", {c: sum((k, c, 18) in BAD for k in hd) for c in CUTS})

# ---- A/D/E/F
Ug = {c: cons(build, [c], L) for c in CUTS}
print("\n== independent recompute L18 held-out domains")
s = {(a, b): np.array([sh(k, a, L, Ug[b]) for k in hd]) for a in CUTS for b in CUTS}
for c in ("goal", "rule", "opportunity"):
    print(f"  d_{c}: {ci(s[(c, c)] - s[('material', 'material')], hd)}   own {np.nanmedian(s[(c, c)]):.3f}")
print(f"  material own {np.nanmedian(s[('material','material')]):.3f}; rule in U_material {np.nanmedian(s[('rule','material')]):.3f}; material in U_rule {np.nanmedian(s[('material','rule')]):.3f}")
print("  paired d_goal - d_rule (= goal own - rule own):", ci(s[("goal", "goal")] - s[("rule", "rule")], hd))
print("  paired d_opp - d_goal:", ci(s[("opportunity", "opportunity")] - s[("goal", "goal")], hd))
print("  full share matrix (rows footprint, cols consensus), medians:")
for a in CUTS:
    print("   ", a[:5], " ".join(f"{np.nanmedian(s[(a, b)]):.3f}" for b in CUTS))

print("\n== robustness of rank r and K (held-out domains, L18): d_goal / d_rule / d_opp (median)")
for r_ in (1, 2, 4, 8, 16):
    for k_ in (3, 5, 10):
        U = {c: cons(build, [c], L, r=r_, k=k_) for c in CUTS}
        ss = {c: np.array([sh(k, c, L, U[c], r=r_) for k in hd]) for c in CUTS}
        print(f"  r={r_:2d} K={k_:2d}: goal {np.nanmedian(ss['goal'] - ss['material']):+.3f}  rule {np.nanmedian(ss['rule'] - ss['material']):+.3f}"
              f"  opp {np.nanmedian(ss['opportunity'] - ss['material']):+.3f}   own: g {np.nanmedian(ss['goal']):.3f} r {np.nanmedian(ss['rule']):.3f} m {np.nanmedian(ss['material']):.3f}")

# ---- G: length correlation
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = ~np.isnan(a) & ~np.isnan(b)
    ra = np.argsort(np.argsort(a[ok])); rb = np.argsort(np.argsort(b[ok])); return np.corrcoef(ra, rb)[0, 1], ok.sum()
print("\n== length: Spearman of held-out own share with span length (32 held-out tasks: domains + families)")
ho = hd + ht
for c in CUTS:
    own = [sh(k, c, L, Ug[c]) for k in ho]
    ln = [INP[k]["cuts"][c][0][1] - INP[k]["cuts"][c][0][0] for k in ho]
    rg = [INP[k]["region"][1] - INP[k]["region"][0] for k in ho]
    print(f"  {c:12s} rho(share, len) {spearman(own, ln)[0]:+.2f}  rho(share, region len) {spearman(own, rg)[0]:+.2f}  len range {min(ln)}-{max(ln)}")
gl = [INP[k]["cuts"]["goal"][0][1] - INP[k]["cuts"]["goal"][0][0] for k in ho]
ml = [INP[k]["cuts"]["material"][0][1] - INP[k]["cuts"]["material"][0][0] for k in ho]
dg = [sh(k, "goal", L, Ug["goal"]) - sh(k, "material", L, Ug["material"]) for k in ho]
print(f"  rho(d_goal, goal len - material len) {spearman(dg, np.array(gl) - np.array(ml))[0]:+.2f}")
# length-matched: goal tasks with length <= median vs >
gl = np.array(gl); og = np.array([sh(k, "goal", L, Ug["goal"]) for k in ho])
m = np.median(gl); print(f"  goal own share: short goals (<= {m:.0f} tok) {np.nanmedian(og[gl <= m]):.3f}, long {np.nanmedian(og[gl > m]):.3f}")
# goal truncation-free check: rule length vs goal; shortest goals vs rule
print(f"  rule own (32 ho) {np.nanmedian([sh(k,'rule',L,Ug['rule']) for k in ho]):.3f}; goals with <= 14 tok: {np.nanmedian(og[gl<=14]):.3f} (n={np.sum(gl<=14)})")

# ---- H: pooled consensus and shuffled-label null
print("\n== pooled goal+material consensus (build), held-out domains L18")
for k_ in (5, 10):
    Up = cons(build, ["goal", "material"], L, k=k_)
    a = np.array([sh(k, "goal", L, Up) for k in hd]); b = np.array([sh(k, "material", L, Up) for k in hd])
    print(f"  K={k_}: goal {np.nanmedian(a):.3f} material {np.nanmedian(b):.3f}  diff {ci(a - b, hd)}")
Up = cons(build, ["goal", "rule", "opportunity", "material"], L, k=5)
print("  all-4-cuts pooled K=5:", {c: round(float(np.nanmedian([sh(k, c, L, Up) for k in hd])), 3) for c in CUTS})
print("  shuffled labels (goal<->material swapped per build task at random), 20 reps: d = s(goal,U_A) - s(mat,U_B)")
ds = []
for rep in range(20):
    flip = rng.random(len(build)) < 0.5
    A = [(k, "material" if f else "goal") for k, f in zip(build, flip)]
    Bp = [(k, "goal" if f else "material") for k, f in zip(build, flip)]
    def consp(pairs):
        rows = [Vr(k, c, L, 8) / np.sqrt(8) for k, c in pairs if (k, c, L) not in BAD]
        return np.linalg.svd(np.vstack(rows), full_matrices=False)[2][:5]
    UA, UB = consp(A), consp(Bp)
    ds.append(np.nanmedian([sh(k, "goal", L, UA) - sh(k, "material", L, UB) for k in hd]))
print(f"  null d: mean {np.mean(ds):+.3f} range [{min(ds):+.3f}, {max(ds):+.3f}]")

# ---- I: where in the region is the footprint energy (first 10 positions)
print("\n== fraction of region footprint energy (|F|^2, L18) in the first 10 region positions (median)")
for c in CUTS:
    fr = []
    for r in R:
        lo, hi = r["region"]; fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)[18, lo:hi] ** 2
        fr.append(fn[:10].sum() / fn.sum())
    print(f"  {c:12s} {np.median(fr):.2f}")

# ---- orthogonal-part baseline: symmetric version for material (material orth to goal top-5)
print("\n== orth test baselines (held-out domains L18)")
for km in (5,):
    Ugk = cons(build, ["goal"], L, k=km); Pg = np.eye(4096) - Ugk.T @ Ugk
    Umo = cons(build, ["material"], L, P=Pg)
    d = [sh(k, "material", L, Umo) - sh(k, "goal", L, Umo) for k in hd]
    print(f"  material component orth to goal top-{km}: material - goal {ci(d, hd)}")
    Umk = cons(build, ["material"], L, k=km); Pm = np.eye(4096) - Umk.T @ Umk
    Ugo = cons(build, ["goal"], L, P=Pm)
    a = [sh(k, "goal", L, Ugo) for k in hd]; b = [sh(k, "material", L, Ugo) for k in hd]
    print(f"  goal orth to material top-{km}: goal {np.nanmedian(a):.3f} material {np.nanmedian(b):.3f}")
