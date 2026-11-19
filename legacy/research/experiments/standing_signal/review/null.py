import json, sys
import numpy as np
R = "<research repo>/"
P = json.load(open(R + "runs/standing_signal/t6_inputs.json"))
KINDS = "ABCDEF"
req = [k for k, r in enumerate(P) if r["variant"] == "goal"]
stmL = [k for k, r in enumerate(P) if r["variant"] == "statement"]
stm = {(P[k]["kind"], P[k]["family"]): k for k in stmL}
assert len(stm) == 48
fam = {}
for k in range(96): fam.setdefault(P[k]["kind"], set()).add(P[k]["family"])
print("families per kind", {k: len(v) for k, v in fam.items()})
allfam = [P[k]["family"] for k in req]; print("unique families over request", len(set(allfam)))

def boot(x, rng):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def loko(z, active, kinds_of, rows, rng, n=10):
    kind_med = {kd: np.median(z[[k for k in rows if kinds_of[k] == kd]], 0) for kd in KINDS}
    passes = 0; out = []
    for h in KINDS:
        tr = [kd for kd in KINDS if kd != h]
        med = np.stack([kind_med[kd] for kd in tr]); cnt = (med > 0.1).sum(0); mean = med.mean(0)
        score = np.where(active, cnt * 1000 + mean, -1e9)
        sel = np.argsort(-score)[:n]
        tasks = [k for k in rows if kinds_of[k] == h]
        t = boot(z[np.ix_(tasks, sel)].mean(1), rng); passes += t[1] > 0; out.append((h, round(t[0], 3), round(t[1], 3), sel))
    return passes, out

name = sys.argv[1] if len(sys.argv) > 1 else "qwenscope"; l = int(sys.argv[2]) if len(sys.argv) > 2 else 18
Z = np.load(R + f"runs/standing_signal/sae_out/sae_{name}_L{l}.npz")
C, G, M = (Z[x].astype(np.float32) for x in ("clean", "goal", "material"))
s = C.mean(0) + 1e-3
active = (C[req] > 0).sum(0) >= 12
kinds_of = {k: P[k]["kind"] for k in range(96)}
rng = np.random.default_rng(0)
z = (M - G) / s
p, o = loko(z, active, kinds_of, req, rng); print(f"{name} L{l} primary reproduce: {p}/6", [(h, a, b) for h, a, b, _ in o])
p, o = loko(-z, active, kinds_of, req, rng); print("NULL reversed (drop more under material than goal):", p, "/6", [(h, a, b) for h, a, b, _ in o])
# also reversed w.r.t. clean: features that RISE under goal cut more than material? same as -z. Another: material cut vs clean only
zm = (C - M) / s
p, o = loko(zm, active, kinds_of, req, rng); print("NULL material-cut drop vs clean ((C-M)/s):", p, "/6", [(h, a, b) for h, a, b, _ in o])
zg = (C - G) / s
p, o = loko(zg, active, kinds_of, req, rng); print("goal-cut drop vs clean ((C-G)/s):", p, "/6", [(h, a, b) for h, a, b, _ in o])
# statement transcripts: same LOKO
p, o = loko(z, active, kinds_of, stmL, rng); print("statement transcripts same LOKO:", p, "/6", [(h, a, b) for h, a, b, _ in o])
# per-transcript sign-flip null (swap goal/material label per transcript)
cnt5 = 0; dist = []
for it in range(100):
    sg = rng.choice([-1, 1], 96)[:, None]
    p, _ = loko(z * sg, active, kinds_of, req, np.random.default_rng(it)); dist.append(p); cnt5 += p >= 5
print("sign-flip null: passes distribution", np.bincount(dist, minlength=7), "frac >=5:", cnt5 / 100)
# kind-label shuffle across request transcripts
dist = []
for it in range(50):
    perm = rng.permutation(req); ko = {k: P[perm[i]]["kind"] for i, k in enumerate(req)}
    p, _ = loko(z, active, ko, req, np.random.default_rng(it)); dist.append(p)
print("kind-shuffle null passes distribution", np.bincount(dist, minlength=7))
