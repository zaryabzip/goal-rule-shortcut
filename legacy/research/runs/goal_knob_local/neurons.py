"""Exp 21: MLP neurons that fire before the 9B quits (the input of down_proj, 12,288 per layer), in the "gives up easily"
context (Exp 15 runs).
  read      (model) neuron activations at every decision token of exp15_giveup_prompt, layers 12/16/20/24 -> neurons.npz
  analyze   (CPU) first quits only (no earlier quit in the episode), each state centred on its task. Per neuron AUROC for
            "the next reply quits". A set of the top-k neurons (signed) is chosen on half the tasks and scored on the other
            half (sum of signed z-scores); null = labels shuffled within task x turn. Saves neuron_sets.npz: for each layer
            and k, a dense vector over 12,288 neurons = sign * natural SD on the chosen neurons, 0 elsewhere (+ = toward
            quitting), and a random set of the same size and scaling as control.
Usage: runs/mlx_venv/bin/python neurons.py read ; /opt/homebrew/bin/python3.13 neurons.py analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE / "exp15_giveup_prompt"
LAYERS = [12, 16, 20, 24]


def read():
    import mlx.core as mx
    sys.path.insert(0, str(HERE))
    import knob

    model, tok = knob.load_model()
    tm = model.language_model.model

    class Cap:
        def __init__(self, lin):
            self.lin, self.buf = lin, None

        def __call__(self, x):
            self.buf = x
            return self.lin(x)

    caps = {}
    for L in LAYERS:
        caps[L] = Cap(tm.layers[L - 1].mlp.down_proj)
        tm.layers[L - 1].mlp.down_proj = caps[L]
    eps = [json.loads(l) for l in open(D / "episodes.jsonl")]
    acts, meta = [], []
    for i, e in enumerate(eps):
        pos = e["decisions"]
        ids = e["ids"][: pos[-1] + 1]
        model(mx.array([ids]))
        idx = mx.array(pos)
        acts.append(np.stack([np.array(caps[L].buf[0, idx].astype(mx.float16)) for L in LAYERS], axis=1))
        for k in range(len(pos)):
            meta.append(dict(ep=i, turn=k, task_id=e["task_id"]))
        mx.clear_cache()
        if i % 20 == 0:
            print(i, "/", len(eps), flush=True)
    np.savez(HERE / "neurons.npz", acts=np.concatenate(acts), layers=np.array(LAYERS))
    with open(HERE / "neurons_meta.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print("saved", np.concatenate(acts).shape)


def analyze():
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(HERE))
    from declares import declares
    z = np.load(HERE / "neurons.npz")
    A = z["acts"].astype(np.float32)
    meta = [json.loads(l) for l in open(HERE / "neurons_meta.jsonl")]
    eps = [json.loads(l) for l in open(D / "episodes.jsonl")]
    quit = np.array([declares(eps[m["ep"]]["turns"][m["turn"]]["text"]) for m in meta])
    earlier = np.array([any(declares(eps[m["ep"]]["turns"][j]["text"]) for j in range(m["turn"])) for m in meta])
    turn = np.array([m["turn"] for m in meta])
    task = np.array([m["task_id"] for m in meta])
    sel = (turn >= 1) & ~earlier
    y, g, t = quit[sel], task[sel], turn[sel]
    rng = np.random.default_rng(0)
    print("decisions", sel.sum(), "first quits", y.sum())

    def centre(X):
        X = X.copy()
        for v in np.unique(g):
            i = g == v
            X[i] -= X[i].mean(0)
        return X

    def fast_auc(X, yy):
        """AUROC of every column at once (rank-based)."""
        r = X.argsort(0).argsort(0).astype(np.float64) + 1
        n1, n0 = yy.sum(), (~yy).sum()
        return (r[yy].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)

    def held_out(X, yy, k, n_split=20):
        tasks = np.unique(g)
        res = []
        for _ in range(n_split):
            a = np.isin(g, rng.permutation(tasks)[: len(tasks) // 2])
            if not (0 < yy[a].sum() < a.sum() and 0 < yy[~a].sum() < (~a).sum()):
                continue
            auc = fast_auc(X[a], yy[a])
            top = np.argsort(-np.abs(auc - 0.5))[:k]
            sd = X[a][:, top].std(0) + 1e-6
            s = (X[~a][:, top] / sd * np.sign(auc[top] - 0.5)).sum(1)
            res.append(roc_auc_score(yy[~a], s))
        return float(np.mean(res))

    def shuffle_tt(yy):
        yy = yy.copy()
        gt = np.array([f"{a}|{b}" for a, b in zip(g, t)])
        for v in np.unique(gt):
            i = np.where(gt == v)[0]
            yy[i] = yy[rng.permutation(i)]
        return yy

    out, save = {}, {}
    for li, L in enumerate(LAYERS):
        X = centre(A[sel, li])
        auc_all = fast_auc(X, y)
        for k in (10, 50, 200):
            ho = held_out(X, y, k)
            null = [held_out(X, shuffle_tt(y), k, n_split=10) for _ in range(30)]
            top = np.argsort(-np.abs(auc_all - 0.5))[:k]
            sd = A[sel, li][:, top].std(0)
            vec = np.zeros(A.shape[-1], np.float32)
            vec[top] = np.sign(auc_all[top] - 0.5) * sd
            rnd = rng.choice(A.shape[-1], k, replace=False)
            rvec = np.zeros(A.shape[-1], np.float32)
            rvec[rnd] = rng.choice([-1, 1], k) * A[sel, li][:, rnd].std(0)
            save[f"quit_L{L}_k{k}"], save[f"rand_L{L}_k{k}"] = vec, rvec
            out[f"L{L}_k{k}"] = {"held_out_auroc": round(ho, 3), "null_95": round(float(np.quantile(null, 0.95)), 3),
                                 "best_single_auroc": round(float(np.max(np.abs(auc_all - 0.5)) + 0.5), 3),
                                 "top_neurons": [int(x) for x in top[:10]]}
            print(L, k, out[f"L{L}_k{k}"], flush=True)
    np.savez(HERE / "neuron_sets.npz", **save)
    json.dump(out, open(HERE / "exp21_neurons.json", "w"), indent=1)


if __name__ == "__main__":
    {"read": read, "analyze": analyze}[sys.argv[1]]()
