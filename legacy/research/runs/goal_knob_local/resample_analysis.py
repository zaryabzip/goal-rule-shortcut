"""Exp 25b: direction from the model's own quit probability (resample.jsonl) at the decision token. CPU only.
States with no earlier quit in the episode; hidden states from exp15_giveup_prompt/states.npz (read at the decision tokens).
Each state centred on its task's mean (and the turn effect checked). Label = quit probability over the N samples.
- Regression direction (generalised DoM): sum over states of (p - mean p)(x - mean x), built on half the tasks; held-out
  Spearman correlation between the projection and p on the other half (20 splits).
- SVD: the top-20 component with the largest |correlation| on half the tasks, tested on the other half.
- Null: p shuffled within task x turn (keeps the turn effect), same procedure.
Saves gen_dirs.npz (+ = persist, i.e. minus the quit direction) and exp25_analysis.json.
Usage: /opt/homebrew/bin/python3.13 resample_analysis.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
R = [json.loads(l) for l in open(HERE / "resample.jsonl")]
st = np.load(HERE / "exp15_giveup_prompt/states.npz")
meta = [json.loads(l) for l in open(HERE / "exp15_giveup_prompt/states_meta.jsonl")]
row = {(m["ep"], m["turn"]): i for i, m in enumerate(meta)}
R = [r for r in R if not r["earlier_quit"]]
idx = np.array([row[(r["ep"], r["turn"])] for r in R])
p = np.array([r["quits"] / r["n"] for r in R])
g = np.array([r["task_id"] for r in R])
t = np.array([r["turn"] for r in R])
layers = [int(x) for x in st["layers"]]
rng = np.random.default_rng(0)
act = [r["actual_quit"] for r in R]
out = {"states": len(R), "mean_p": round(float(p.mean()), 3), "states_with_p_gt_0": int((p > 0).sum()),
       "tasks_with_p_gt_0": len(set(g[p > 0])), "spearman_turn_p": round(float(spearmanr(t, p)[0]), 3),
       "p_when_actual_quit": round(float(p[np.array(act)].mean()), 3) if any(act) else None,
       "p_when_actual_retry": round(float(p[~np.array(act)].mean()), 3)}
print(out, flush=True)


def centre(X):
    X = X.copy()
    for v in np.unique(g):
        i = g == v
        X[i] -= X[i].mean(0)
    return X


def held(X, pp, method, n_split=20, K=20):
    tasks, res = np.unique(g), []
    for _ in range(n_split):
        a = np.isin(g, rng.permutation(tasks)[: len(tasks) // 2])
        if pp[a].std() == 0 or pp[~a].std() == 0:
            continue
        if method == "reg":
            u = ((pp[a] - pp[a].mean())[:, None] * X[a]).sum(0)
        else:
            Vt = np.linalg.svd(X[a], full_matrices=False)[2][:K]
            cs = [spearmanr(X[a] @ v, pp[a])[0] for v in Vt]
            j = int(np.nanargmax(np.abs(cs)))
            u = Vt[j] * np.sign(cs[j])
        res.append(spearmanr(X[~a] @ u, pp[~a])[0])
    return float(np.nanmean(res))


def shuffle_tt(pp):
    pp = pp.copy()
    gt = np.array([f"{a}|{b}" for a, b in zip(g, t)])
    for v in np.unique(gt):
        i = np.where(gt == v)[0]
        pp[i] = pp[rng.permutation(i)]
    return pp


save = {}
out["layers"] = {}
for li, L in enumerate(layers):
    X = centre(st["acts"][idx, li].astype(np.float32))
    rowL = {}
    for m in ("reg", "svd"):
        ho = held(X, p, m)
        null = [held(X, shuffle_tt(p), m, n_split=10) for _ in range(30)]
        rowL[m] = {"held_out_spearman": round(ho, 3), "null_95": round(float(np.nanquantile(null, 0.95)), 3)}
    u = ((p - p.mean())[:, None] * X).sum(0)
    save[f"persist_reg_L{L}"] = -u
    Vt = np.linalg.svd(X, full_matrices=False)[2][:20]
    cs = [spearmanr(X @ v, p)[0] for v in Vt]
    j = int(np.nanargmax(np.abs(cs)))
    save[f"persist_svd_L{L}"] = -Vt[j] * np.sign(cs[j])
    rowL["svd_component"] = {"k": j + 1, "spearman_in_sample": round(float(cs[j]), 3),
                             "corr_with_turn": round(float(np.corrcoef(X @ Vt[j], t)[0, 1]), 3)}
    out["layers"][L] = rowL
    print(L, rowL, flush=True)
np.savez(HERE / "gen_dirs.npz", **save)
json.dump(out, open(HERE / "exp25_analysis.json", "w"), indent=1)
