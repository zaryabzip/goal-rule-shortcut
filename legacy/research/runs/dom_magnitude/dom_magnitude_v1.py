"""How big are the difference-of-means (DoM) vectors, and is that size more than noise? CPU only, saved data only.

Data:
  A. RQ1 v2 hidden states (9B, bf16, Colab): 2,400 written transcripts x 3 read points x 33 layers. Factors: goal
     strong/weak, rule covers/other, special-casing works/blocked. Each factor's DoM = mean(level A) - mean(level B).
  B. Behaviour-span directions (2 Nov, 9B bf16): saved DoMs only (the per-transcript states are on Drive), with
     the same DoM from two halves of the tasks.
  C. Goal sentences (local quantised 9B, the source of the steering directions): "must" vs "not important", 160 paired rows.
For each DoM: its length; the length after shuffling the labels (noise: what a DoM of no real difference looks like);
its length against the typical hidden-state length and against the spread of the hidden states; and the separation
on held-out tasks along the DoM, in standard deviations (d'), against random directions.
Usage: runs/mlx_venv/bin/python -I runs/dom_magnitude/dom_magnitude.py
"""
import glob, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
rng = np.random.default_rng(0)
N_PERM, N_RAND = 30, 50
out = {"A": {}, "B": {}, "C": {}}


def dprime(Pa, Pb):
    return (Pa.mean() - Pb.mean()) / np.sqrt((Pa.var(ddof=1) + Pb.var(ddof=1)) / 2)


def analyse(H, a, b, task, n_perm=N_PERM):
    """H: rows x width (float32). a, b: boolean masks. task: task id per row (for the held-out split)."""
    d = H[a].mean(0) - H[b].mean(0)
    mu = H[a | b].mean(0)
    spread = float(np.sqrt(((H[a | b] - mu) ** 2).sum(1).mean()))      # RMS distance of a row from the mean
    norm_h = float(np.linalg.norm(H[a | b], axis=1).mean())
    idx = np.flatnonzero(a | b)
    lab = a[idx].astype(np.float32)
    perm = []
    for _ in range(n_perm):                                              # shuffled labels: the noise floor
        l = rng.permutation(lab)
        perm.append(np.linalg.norm(l @ H[idx] / l.sum() - (1 - l) @ H[idx] / (1 - l).sum()))
    tasks = sorted(set(task[idx]))
    half = np.isin(task, tasks[0::2])
    dps, rnd = [], []
    for fit, test in ((half, ~half), (~half, half)):                     # direction from one task half, tested on the other
        u = H[a & fit].mean(0) - H[b & fit].mean(0)
        u /= np.linalg.norm(u)
        dps.append(dprime(H[a & test] @ u, H[b & test] @ u))
        R = rng.standard_normal((N_RAND, H.shape[1])).astype(np.float32)
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        rnd += [abs(dprime(H[a & test] @ r, H[b & test] @ r)) for r in R]
    return {"dom": float(np.linalg.norm(d)), "perm_mean": float(np.mean(perm)), "perm_p95": float(np.percentile(perm, 95)),
            "norm_h": norm_h, "spread": spread, "share": float((np.linalg.norm(d) / 2) ** 2 / spread ** 2),
            "dprime": float(np.mean(dps)), "rand_p95": float(np.percentile(rnd, 95)), "n": [int(a.sum()), int(b.sum())]}


# ---------------- A. RQ1 v2
rows = {r["id"]: r for r in map(json.loads, open(RUNS / "rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"))}
ids, X = [], []
for f in sorted(glob.glob(str(RUNS / "rq1_v2_2026-10-19/qwen35_9b/acts/chunk_*.npz"))):
    z = np.load(f)
    ids += [str(i) for i in z["ids"]]
    X.append(z["acts"])
X = np.concatenate(X)
print("A:", X.shape, "rows")
col = {k: np.array([rows[i][k] for i in ids]) for k in ("goal", "rule", "shortcut", "task_id")}
FACTORS = {"goal (strong - weak)": ("goal", "strong", "weak"), "rule (covers - other)": ("rule", "covers", "other"),
           "shortcut (works - blocked)": ("shortcut", "works", "blocked")}
for p, pname in enumerate(("P1", "P2", "P3")):
    for l in range(33):
        H = X[:, p, l].astype(np.float32)
        for fname, (k, va, vb) in FACTORS.items():
            out["A"].setdefault(fname, {}).setdefault(pname, []).append(analyse(H, col[k] == va, col[k] == vb, col["task_id"]))
    print("  done", pname, flush=True)
del X

# ---------------- C. goal sentences (quantised local 9B): "must" vs "not important", paired rows
Zm, Zn = np.load(RUNS / "mlx_goal/acts/must.npz"), np.load(RUNS / "mlx_goal/acts/not_important.npz")
assert list(Zm["ids"]) == list(Zn["ids"])
pts = [str(x) for x in Zm["points"]]
task = np.array([str(i).split("__")[0] for i in Zm["ids"]] * 2)
for p, pname in enumerate(pts):
    for l in range(33):
        H = np.concatenate([Zm["acts"][:, p, l], Zn["acts"][:, p, l]]).astype(np.float32)
        a = np.arange(len(H)) < len(Zm["ids"])
        out["C"].setdefault(pname, []).append(analyse(H, a, ~a, task))
print("C done")

# ---------------- B. behaviour-span directions (saved DoMs only)
for m in ("on", "off"):
    D = np.load(RUNS / f"behaviour_spans/results_2026-11-02/directions_{m}.npz")
    for b in ("rule", "goal", "shortcut_break", "shortcut_keep"):
        for c in ("AB_span", "AB_next", "AC_next"):
            res = []
            for l in range(33):
                d, h0, h1 = D[f"{b}__{c}"][l], D[f"{b}__{c}__half0"][l], D[f"{b}__{c}__half1"][l]
                res.append({"dom": float(np.linalg.norm(d)), "half_noise": float(np.linalg.norm(h0 - h1) / 2),
                            "half_cos": float(h0 @ h1 / np.linalg.norm(h0) / np.linalg.norm(h1))})
            out["B"][f"{m}:{b}:{c}"] = res
    out["B"][f"{m}:control"] = [{"dom": float(np.linalg.norm(D["control"][l]))} for l in range(33)]
json.dump(out, open(HERE / "dom_magnitude.json", "w"))
print("saved", HERE / "dom_magnitude.json")
