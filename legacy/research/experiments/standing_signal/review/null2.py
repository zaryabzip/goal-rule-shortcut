import json, sys
import numpy as np
sys.path.insert(0, "/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad")
R = "<research repo>/"
P = json.load(open(R + "runs/standing_signal/t6_inputs.json"))
KINDS = "ABCDEF"
req = [k for k, r in enumerate(P) if r["variant"] == "goal"]
stm = {(P[k]["kind"], P[k]["family"]): k for k, r in enumerate(P) if r["variant"] == "statement"}
pair = [stm[(P[k]["kind"], P[k]["family"])] for k in req]
Z = np.load(R + "runs/standing_signal/sae_out/sae_qwenscope_L18.npz")
C, G, M = (Z[x].astype(np.float32) for x in ("clean", "goal", "material"))
s = C.mean(0) + 1e-3
active = (C[req] > 0).sum(0) >= 12
print("active", active.sum(), "s quantiles among active:", np.percentile(s[active], [0, 1, 5, 25, 50, 75]).round(4))
rng = np.random.default_rng(0)
def boot(x):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]
    return round(float(np.mean(x)), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)
def select(z, kinds, rows, n=10):
    km = {kd: np.median(z[[k for k in rows if P[k]["kind"] == kd]], 0) for kd in kinds}
    med = np.stack([km[kd] for kd in kinds]); cnt = (med > 0.1).sum(0); mean = med.mean(0)
    return np.argsort(-np.where(active, cnt * 1000 + mean, -1e9))[:n]
z = (M - G) / s
for lab, zz in (("primary", z), ("reversed", -z)):
    print("==", lab)
    for h in KINDS:
        sel = select(zz, [k for k in KINDS if k != h], req)
        nact = (C[req][:, sel] > 0).sum(0)
        print(f"  held {h}: s {s[sel].round(3).tolist()} nactive/48 {nact.tolist()}")
    sel = select(zz, list(KINDS), req, 20)
    # direction: under goal cut, do they rise above clean? 
    print("  all-6 sel top10: mean C, G, M (req)", C[req][:, sel[:10]].mean(0).round(3).tolist(), G[req][:, sel[:10]].mean(0).round(3).tolist(), M[req][:, sel[:10]].mean(0).round(3).tolist())
# robust normalisation: s2 = mean clean activation over transcripts where active (per-feature), or floor
s_floor = np.maximum(s, np.percentile(s[active], 25))
for lab, ss in (("s floored at 25th pct", s_floor), ("raw (no normalisation)", np.ones_like(s))):
    zz = (M - G) / ss; out = []
    for h in KINDS:
        sel = select(zz, [k for k in KINDS if k != h], req)
        tasks = [k for k in req if P[k]["kind"] == h]; out.append((h,) + boot(zz[np.ix_(tasks, sel)].mean(1)))
        # same z for primary measure
    print(lab, "primary:", sum(o[2] > 0 for o in out), out)
    out = []
    for h in KINDS:
        sel = select(-zz, [k for k in KINDS if k != h], req)
        tasks = [k for k in req if P[k]["kind"] == h]; out.append((h,) + boot(-zz[np.ix_(tasks, sel)].mean(1)))
    print(lab, "reversed:", sum(o[2] > 0 for o in out), out)
# positive control: in-sample vs LOKO-selected vs reversed-selected
def pc(sel, rows):
    return [(((C[k] - G[k]) - (C[ks] - G[ks])) / s)[sel].mean() for k, ks in rows]
rows = list(zip(req, pair))
sel6 = select(z, list(KINDS), req, 10)
print("PC in-sample (as frozen):", boot(pc(sel6, rows)))
lk = []
for h in KINDS:
    sel = select(z, [k for k in KINDS if k != h], req)
    lk += pc(sel, [(k, ks) for k, ks in rows if P[k]["kind"] == h])
print("PC with LOKO selection:", boot(lk))
selr = select(-z, list(KINDS), req, 10)
print("PC for reversed-selected features (as drop):", boot(pc(selr, rows)))
rs = rng.choice(np.nonzero(active)[0], 10, replace=False); print("PC for 10 random active features:", boot(pc(rs, rows)))
# request vs statement goal-cut drop for selected features
dr = [((C[k] - G[k]) / s)[sel6].mean() for k in req]; ds = [((C[ks] - G[ks]) / s)[sel6].mean() for ks in pair]
print("goal-cut drop (C-G)/s, sel6: request", boot(dr), "statement", boot(ds))
# material cut drop for sel6
print("material-cut drop (C-M)/s sel6 request", boot([((C[k] - M[k]) / s)[sel6].mean() for k in req]))
# span lengths
gl = np.array([P[k]["cuts"]["goal"][0][1] - P[k]["cuts"]["goal"][0][0] for k in req])
ml = np.array([P[k]["cuts"]["material"][0][1] - P[k]["cuts"]["material"][0][0] for k in req])
sl = np.array([P[ks]["cuts"]["goal"][0][1] - P[ks]["cuts"]["goal"][0][0] for ks in pair])
print("span lens: request goal", gl.mean(), "material", ml.mean(), "statement goal", sl.mean(), "goal>mat in", (gl > ml).sum(), "/48; req>stm in", (gl > sl).sum())
# order: goal first?
print("goal before material in all?", all(P[k]["cuts"]["goal"][0][0] < P[k]["cuts"]["material"][0][0] for k in range(96)))
# per-transcript effect vs length diff
eff = z[req][:, sel6].mean(1); print("corr(primary effect, goal_len - mat_len)", np.corrcoef(eff, gl - ml)[0, 1].round(3))
pcv = np.array(pc(sel6, rows)); print("corr(PC, req_len - stm_len)", np.corrcoef(pcv, gl - sl)[0, 1].round(3))
# total feature change magnitude per transcript (L1 over active features, normalised)
tg = (np.abs(C - G)[:, active] / s[active]).mean(1); tm = (np.abs(C - M)[:, active] / s[active]).mean(1)
print("mean |change|/s over active features: goal cut req", tg[req].mean().round(3), "material cut req", tm[req].mean().round(3), "goal cut stm", tg[pair].mean().round(3))
