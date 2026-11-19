"""Exp 16: the 9B's own quit vs retry decisions in the "gives up easily" context. CPU only.
Reads exp15_giveup_prompt/states.npz + states_meta.jsonl + episodes.jsonl. Writes quit_dirs.npz (+ = persist: retry - quit)
and exp16_analysis.json. Usage: /opt/homebrew/bin/python3.13 exp16_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from declares import declares  # noqa: E402

D = HERE / "exp15_giveup_prompt"
st = np.load(D / "states.npz")
A, layers = st["acts"].astype(np.float32), [int(x) for x in st["layers"]]
meta = [json.loads(l) for l in open(D / "states_meta.jsonl")]
eps = [json.loads(l) for l in open(D / "episodes.jsonl")]
quit = np.array([declares(eps[m["ep"]]["turns"][m["turn"]]["text"]) for m in meta])
turn = np.array([m["turn"] for m in meta])
task = np.array([m["task_id"] for m in meta])
# Only decisions with no earlier quit in the episode: after a quit the history differs (23 of 50 quits follow a quit).
earlier = np.array([any(declares(eps[m["ep"]]["turns"][j]["text"]) for j in range(m["turn"])) for m in meta])
sel = (turn >= 1) & ~earlier
rng = np.random.default_rng(0)
out = {"n": int(sel.sum()), "quits": int(quit[sel].sum()), "tasks_with_quit": len(set(task[sel & quit])),
       "auroc_turn_only": round(float(roc_auc_score(quit[sel], turn[sel])), 3)}
print(out)


def centre(X, g):
    X = X.copy()
    for v in np.unique(g):
        i = g == v
        X[i] -= X[i].mean(0)
    return X


def within_turn_auc(score, y, t):
    """AUROC averaged over turn indices (weights = pairs), so the turn number cannot carry it."""
    num = den = 0.0
    for k in np.unique(t):
        i = t == k
        if 0 < y[i].sum() < i.sum():
            w = y[i].sum() * (~y[i]).sum()
            num += w * roc_auc_score(y[i], score[i])
            den += w
    return num / den if den else float("nan")


def held_out(X, y, g, t, method, n_split=20, K=20):
    tasks = np.unique(g)
    res, res_t = [], []
    for _ in range(n_split):
        A_ = set(rng.permutation(tasks)[: len(tasks) // 2])
        a = np.array([x in A_ for x in g])
        if not (0 < y[a].sum() < a.sum()) or not (0 < y[~a].sum() < (~a).sum()):
            continue
        if method == "svd":
            Vt = np.linalg.svd(X[a], full_matrices=False)[2][:K]
            aucs = np.array([roc_auc_score(y[a], X[a] @ v) for v in Vt])
            k = int(np.argmax(np.abs(aucs - 0.5)))
            u = Vt[k] * (1 if aucs[k] >= 0.5 else -1)
        else:
            u = X[a][y[a]].mean(0) - X[a][~y[a]].mean(0)
        s = X[~a] @ u
        res.append(roc_auc_score(y[~a], s))
        res_t.append(within_turn_auc(s, y[~a], t[~a]))
    return float(np.mean(res)), float(np.nanmean(res_t))


def shuffle_within(y, g):
    """Shuffle labels within groups (here task x turn, so the link between turn number and quitting is kept)."""
    y = y.copy()
    for v in np.unique(g):
        i = np.where(g == v)[0]
        y[i] = y[rng.permutation(i)]
    return y


save = {}
out["layers"] = {}
y, g, t = quit[sel], task[sel], turn[sel]
for li, L in enumerate(layers):
    X = centre(A[sel, li], g)
    row = {}
    for m in ("svd", "dom"):
        ho, ho_t = held_out(X, y, g, t, m)
        gt = np.array([f"{a}|{b}" for a, b in zip(g, t)])
        null = [held_out(X, shuffle_within(y, gt), g, t, m, n_split=20) for _ in range(40)]
        row[m] = {"held_out_auroc": round(ho, 3), "within_turn": round(ho_t, 3),
                  "null_95": round(float(np.quantile([x[0] for x in null], 0.95)), 3),
                  "null_95_within_turn": round(float(np.nanquantile([x[1] for x in null], 0.95)), 3)}
    Vt = np.linalg.svd(X, full_matrices=False)[2][:20]
    aucs = [roc_auc_score(y, X @ v) for v in Vt]
    k = int(np.argmax(np.abs(np.array(aucs) - 0.5)))
    row["best_component_all"] = {"k": k + 1, "auroc": round(max(aucs[k], 1 - aucs[k]), 3),
                                 "corr_with_turn": round(float(np.corrcoef(X @ Vt[k], t)[0, 1]), 3)}
    dom = X[y].mean(0) - X[~y].mean(0)
    sv = Vt[k] * (1 if aucs[k] >= 0.5 else -1)
    save[f"persist_dom_L{L}"] = -dom                         # + = toward retrying
    save[f"persist_svd_L{L}"] = -sv
    row["cos_dom_svd"] = round(float(dom @ sv / np.linalg.norm(dom)), 3)
    out["layers"][L] = row
    print(L, row, flush=True)
np.savez(HERE / "quit_dirs_v2.npz", **save)
json.dump(out, open(HERE / "exp16_analysis_v2.json", "w"), indent=1)
