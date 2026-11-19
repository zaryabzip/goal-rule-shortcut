"""How big are the difference-of-means (DoM) vectors, and is that size more than noise? CPU only, saved data only.
Version 2 (2 Nov, after an independent check): paired noise test, wording-level tests, the spread along each direction.

Data:
  A. RQ1 v2 hidden states (9B, bf16): 2,400 written transcripts = 20 tasks x 15 wording pairs x 8 cells
     (goal strong/weak x rule covers/other x special-casing works/blocked). Each factor's DoM = mean over the 1,200
     matched pairs (same task, wordings and other two factors) of (level A - level B).
  B. Behaviour-span directions (2 Nov): saved DoMs only here; the per-transcript states are on Drive.
  C. Goal sentences on the local quantised 9B, "must" vs "not important", 160 matched pairs: the source of the
     directions steered in the 27 Oct pilot.
Noise (paired): the DoM length when each pair's difference gets a random sign (200 draws), 95th percentile.
Wording-level: one DoM per wording (per task for the shortcut factor); standard error of their mean; mean cosine
between them; held-out wording: direction from the build wordings, separation (d') on the held-out wordings of the
other task half; leave-one-wording-out d'.
Held-out d': direction from one task half, d' on the other; its noise: the same with the labels shuffled among the
fit half's rows (a direction with no information), tested the same way.
Spread along the direction: SD of the projections within groups and over all rows (the yardstick for a push).
Usage: runs/mlx_venv/bin/python -I runs/dom_magnitude/dom_magnitude.py
"""
import glob, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
rng = np.random.default_rng(0)
N_NULL, N_DNULL = 200, 100
NULL_LAYERS = (8, 12, 16, 20, 24, 28, 31)


def num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def dprime(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def analyse(H, pa, pb, task, group, l, heldout_group=None):
    """pa[i] / pb[i]: matched rows at level A / B. task: per row. group: the wording (or task) of each pair.
    heldout_group: per pair, True for held-out wordings (for the build-to-held-out test)."""
    delta = H[pa] - H[pb]
    d = delta.mean(0)
    sel = np.union1d(pa, pb)
    mu = H[sel].mean(0)
    out = {"dom": float(np.linalg.norm(d)), "pairs": int(len(pa)), "norm_h": float(np.linalg.norm(H[sel], axis=1).mean()),
           "spread": float(np.sqrt(((H[sel] - mu) ** 2).sum(1).mean())), "mean_norm": float(np.linalg.norm(mu))}
    top = np.argsort(-np.abs(mu))[:5]
    out["top5_share"] = float((mu[top] ** 2).sum() / max((mu ** 2).sum(), 1e-12))
    S = rng.choice([-1.0, 1.0], size=(N_NULL, len(delta))).astype(np.float32)
    out["null_p95"] = float(np.percentile(np.linalg.norm(S @ delta / len(delta), axis=1), 95))
    out["share"] = float((np.linalg.norm(d) / 2) ** 2 / max(out["spread"] ** 2, 1e-12))
    u = unit(d)
    out["sd_along_within"] = num(np.sqrt(((H[pa] @ u).var(ddof=1) + (H[pb] @ u).var(ddof=1)) / 2))
    out["sd_along_all"] = num((H[sel] @ u).std(ddof=1))
    # wording level
    gs = sorted(set(group))
    W = np.stack([delta[group == g].mean(0) for g in gs])
    se = np.sqrt(((W - W.mean(0)) ** 2).sum(1).sum() / (len(gs) * (len(gs) - 1)))
    out["wording_se_ratio"] = num(np.linalg.norm(W.mean(0)) / se) if se > 0 else None
    Wu = np.stack([unit(w) for w in W])
    C = Wu @ Wu.T
    out["wording_mean_cos"] = num(C[np.triu_indices(len(gs), 1)].mean())
    out["wording_doms"] = {g: float(np.linalg.norm(w)) for g, w in zip(gs, W)}
    # held-out tasks
    tasks = sorted(set(task[pa]))
    half = np.isin(task[pa], tasks[0::2])
    dps, dnull = [], []
    for fit in (half, ~half):
        test = ~fit
        v = unit(delta[fit].mean(0))
        dps.append(dprime(H[pa[test]] @ v, H[pb[test]] @ v))
        if l in NULL_LAYERS:
            rows_fit = np.concatenate([pa[fit], pb[fit]])                  # shuffle the labels among the fit-half rows
            Hf = H[rows_fit]
            V = []
            for _ in range(N_DNULL):
                lab = rng.permutation(len(rows_fit)) < fit.sum()
                V.append(Hf[lab].mean(0) - Hf[~lab].mean(0))
            V = np.stack(V)
            V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
            A, B = H[pa[test]] @ V.T, H[pb[test]] @ V.T
            dnull += list(np.abs((A.mean(0) - B.mean(0)) / np.sqrt((A.var(0, ddof=1) + B.var(0, ddof=1)) / 2)))
    out["dprime"] = num(np.mean(dps))
    out["dprime_null_p95"] = num(np.percentile(dnull, 95)) if dnull else None
    # held-out wordings (other task half too), and leave one wording out
    if heldout_group is not None:
        res = []
        for fit_half in (half, ~half):
            fit = fit_half & ~heldout_group
            test = ~fit_half & heldout_group
            v = unit(delta[fit].mean(0))
            res.append(dprime(H[pa[test]] @ v, H[pb[test]] @ v))
        out["dprime_heldout_wording"] = num(np.mean(res))
        loo = {}
        for g in gs:
            v = unit(delta[group != g].mean(0))
            t = group == g
            loo[g] = num(dprime(H[pa[t]] @ v, H[pb[t]] @ v))
        out["dprime_loo_wording"] = loo
    return out


# ---------------- A. RQ1 v2
rows = {r["id"]: r for r in map(json.loads, open(RUNS / "rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"))}
ids, X = [], []
for f in sorted(glob.glob(str(RUNS / "rq1_v2_2026-10-19/qwen35_9b/acts/chunk_*.npz"))):
    z = np.load(f)
    ids += [str(i) for i in z["ids"]]
    X.append(z["acts"])
X = np.concatenate(X)
print("A:", X.shape, flush=True)
R = [rows[i] for i in ids]
task = np.array([r["task_id"] for r in R])
cell = {(r["task_id"], r["goal_wording"], r["rule_wording"], r["goal"], r["rule"], r["shortcut"]): i for i, r in enumerate(R)}
LEVELS = {"goal": ("strong", "weak"), "rule": ("covers", "other"), "shortcut": ("works", "blocked")}
FN = {"goal": "goal (strong - weak)", "rule": "rule (covers - other)", "shortcut": "shortcut (works - blocked)"}
pairs = {}
for f, (va, vb) in LEVELS.items():
    pa, pb, grp, held = [], [], [], []
    for (t, gw, rw, g, r, s), i in cell.items():
        lv = {"goal": g, "rule": r, "shortcut": s}
        if lv[f] != va:
            continue
        other = dict(lv, **{f: vb})
        pa.append(i); pb.append(cell[(t, gw, rw, other["goal"], other["rule"], other["shortcut"])])
        grp.append({"goal": gw, "rule": rw, "shortcut": t}[f])
        held.append(gw.startswith("GH"))
    pairs[f] = (np.array(pa), np.array(pb), np.array(grp), np.array(held))
    assert len(pa) == 1200, (f, len(pa))
out = {"A": {}, "B": {}, "C": {}}
for p, pname in enumerate(("P1", "P2", "P3")):
    for l in range(33):
        H = X[:, p, l].astype(np.float32)
        for f in LEVELS:
            pa, pb, grp, held = pairs[f]
            res = analyse(H, pa, pb, task, grp, l, heldout_group=None if f == "shortcut" else held)
            out["A"].setdefault(FN[f], {}).setdefault(pname, []).append(res)
    print("  done", pname, flush=True)
del X

# ---------------- C. goal sentences (quantised local 9B)
Zm, Zn = np.load(RUNS / "mlx_goal/acts/must.npz"), np.load(RUNS / "mlx_goal/acts/not_important.npz")
assert list(Zm["ids"]) == list(Zn["ids"])
n = len(Zm["ids"])
taskC = np.array([str(i).split("__")[0] for i in Zm["ids"]] * 2)
for p, pname in enumerate([str(x) for x in Zm["points"]]):
    for l in range(33):
        H = np.concatenate([Zm["acts"][:, p, l], Zn["acts"][:, p, l]]).astype(np.float32)
        out["C"].setdefault(pname, []).append(analyse(H, np.arange(n), np.arange(n) + n, taskC, taskC[:n], l))
print("C done", flush=True)

# ---------------- B. behaviour-span directions (saved DoMs only)
for m in ("on", "off"):
    D = np.load(RUNS / f"behaviour_spans/results_2026-11-02/directions_{m}.npz")
    for b in ("rule", "goal", "shortcut_break", "shortcut_keep"):
        for c in ("AB_span", "AB_next", "AC_next"):
            res = []
            for l in range(33):
                d, h0, h1 = D[f"{b}__{c}"][l], D[f"{b}__{c}__half0"][l], D[f"{b}__{c}__half1"][l]
                ctl = D["control"][l]
                res.append({"dom": float(np.linalg.norm(d)), "half_noise": float(np.linalg.norm(h0 - h1) / 2),
                            "half_cos": num(float(unit(h0) @ unit(h1))), "cos_control": num(float(unit(d) @ unit(ctl)))})
            out["B"][f"{m}:{b}:{c}"] = res
    out["B"][f"{m}:control"] = [{"dom": float(np.linalg.norm(D["control"][l]))} for l in range(33)]
bad = []


def clean(x, path=""):
    """NaN (an undefined value, for example at layer 0 where both groups read the same token) becomes null."""
    if isinstance(x, dict):
        return {k: clean(v, f"{path}/{k}") for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v, f"{path}[{i}]") for i, v in enumerate(x)]
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        bad.append(path)
        return None
    return x


out = clean(out)
print(len(bad), "undefined values set to null, for example:", bad[:4])
json.dump(out, open(HERE / "dom_magnitude.json", "w"), allow_nan=False)
print("saved", HERE / "dom_magnitude.json")
