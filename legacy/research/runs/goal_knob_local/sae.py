"""Exp 23b/c: SAE features (Qwen3.5-4B, decoderesearch/qwen-3.5-saes, layer 15 = our hidden state 16) at decision tokens.
  analyze DIR      (CPU) features at the decision tokens of DIR (states.npz from `KNOB_MODEL=4b knob.py read DIR`).
                   First quits (strict label, no earlier quit) vs retries, after a failure. Features active in >= 5% of
                   states; per-feature AUROC on activations centred within task; a signed top-k set chosen on half the
                   tasks and scored on the other half; null = labels shuffled within task x turn. -> DIR/sae_analysis.json
  replies DIR      (model) mean feature activation over the model's quit replies vs retry replies (reply tokens), and the
                   top tokens of each top feature's decoder direction through the unembedding -> DIR/sae_replies.json
  vectors DIR K    unit decoder directions of the top-K quit features (+ = toward quitting) and of 4 random active features
                   -> DIR/sae_vecs.npz (for knob steering at layer 16)
Encoding: f = pre * (pre > threshold), pre = (h - b_dec) @ W_enc + b_enc (JumpReLU, apply_b_dec_to_input).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SAE = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--decoderesearch--qwen-3.5-saes/snapshots/*/qwen-3.5-4b/"
                    "btk-mat-layer-15-k-100/sae_weights.safetensors"))[0]
L = 16
sys.path.insert(0, str(HERE))


def load():
    from safetensors.numpy import load_file
    return load_file(SAE)


def encode(z, h):
    pre = (h - z["b_dec"]) @ z["W_enc"] + z["b_enc"]
    return pre * (pre > z["threshold"])


def labels(d):
    from declares import declares_strict
    T = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
    eps = [json.loads(l) for l in open(d / "episodes.jsonl")]
    meta = [json.loads(l) for l in open(d / "states_meta.jsonl")]
    q = lambda m, k: declares_strict(eps[m["ep"]]["turns"][k]["text"], T[m["task_id"]])
    quit = np.array([q(m, m["turn"]) for m in meta])
    earlier = np.array([any(q(m, j) for j in range(m["turn"])) for m in meta])
    fam = np.array([m["family"] for m in meta])
    sel = (np.array([m["turn"] for m in meta]) >= 1) & ~earlier & (fam != "coding")
    return eps, meta, quit, sel


def analyze(d):
    from sklearn.metrics import roc_auc_score
    z = load()
    st = np.load(d / "states.npz")
    H = st["acts"][:, list(st["layers"]).index(L)].astype(np.float32)
    eps, meta, quit, sel = labels(d)
    F = encode(z, H[sel])
    y = quit[sel]
    g = np.array([m["task_id"] for m in meta])[sel]
    t = np.array([m["turn"] for m in meta])[sel]
    active = (F > 0).mean(0) >= 0.05
    Fa, idx = F[:, active], np.where(active)[0]
    print(f"{sel.sum()} decisions, {y.sum()} first quits in {len(set(g[y]))} tasks; {active.sum()} features active in >= 5%", flush=True)
    Xc = Fa.copy()
    for v in np.unique(g):
        i = g == v
        Xc[i] -= Xc[i].mean(0)
    rng = np.random.default_rng(0)

    def fast_auc(X, yy):
        r = X.argsort(0).argsort(0).astype(np.float64) + 1
        n1, n0 = yy.sum(), (~yy).sum()
        return (r[yy].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)

    def held_out(yy, k, n_split=20):
        tasks, res = np.unique(g), []
        for _ in range(n_split):
            a = np.isin(g, rng.permutation(tasks)[: len(tasks) // 2])
            if not (0 < yy[a].sum() < a.sum() and 0 < yy[~a].sum() < (~a).sum()):
                continue
            auc = fast_auc(Xc[a], yy[a])
            top = np.argsort(-np.abs(auc - 0.5))[:k]
            sd = Xc[a][:, top].std(0) + 1e-6
            res.append(roc_auc_score(yy[~a], (Xc[~a][:, top] / sd * np.sign(auc[top] - 0.5)).sum(1)))
        return float(np.mean(res)) if res else float("nan")

    def shuffle_tt(yy):
        yy = yy.copy()
        gt = np.array([f"{a}|{b}" for a, b in zip(g, t)])
        for v in np.unique(gt):
            i = np.where(gt == v)[0]
            yy[i] = yy[rng.permutation(i)]
        return yy

    out = {"decisions": int(sel.sum()), "first_quits": int(y.sum()), "active_features": int(active.sum()), "k": {}}
    auc_all = fast_auc(Xc, y)
    for k in (1, 5, 20, 100):
        ho = held_out(y, k)
        null = [held_out(shuffle_tt(y), k, n_split=10) for _ in range(30)]
        out["k"][k] = {"held_out_auroc": round(ho, 3), "null_95": round(float(np.nanquantile(null, 0.95)), 3)}
        print(k, out["k"][k], flush=True)
    order = np.argsort(-np.abs(auc_all - 0.5))[:20]
    out["top_features"] = [{"feature": int(idx[j]), "auroc": round(float(auc_all[j]), 3)} for j in order]
    print("top features (in-sample):", out["top_features"][:10])
    json.dump(out, open(d / "sae_analysis.json", "w"), indent=1)


def replies(d):
    import mlx.core as mx
    import knob
    from directions import forward
    z = load()
    model, tok = knob.load_model()
    eps, meta, quit, sel = labels(d)
    sums = {True: 0, False: 0}
    n = {True: 0, False: 0}
    for m, q, s in zip(meta, quit, sel):
        if not s:
            continue
        e = eps[m["ep"]]
        k = m["turn"]
        a0 = e["decisions"][k] + 1
        nt = e["turns"][k]["n_tokens"]
        if nt == 0:
            continue
        _, st = forward(model, e["ids"][: a0 + nt])
        h = np.array(st[a0:a0 + nt, knob.READ_LAYERS.index(L)].astype(mx.float32))
        sums[bool(q)] = sums[bool(q)] + encode(z, h).mean(0)
        n[bool(q)] += 1
        mx.clear_cache()
    diff = sums[True] / max(1, n[True]) - sums[False] / max(1, n[False])
    top = np.argsort(-diff)[:20]
    W = model.language_model.model.embed_tokens.weight.astype(mx.float32)
    out = {"n_quit_replies": n[True], "n_retry_replies": n[False], "features": []}
    for f in top:
        logits = np.array(W @ mx.array(z["W_dec"][f]))
        toks = [tok.decode([int(i)]) for i in np.argsort(-logits)[:8]]
        out["features"].append({"feature": int(f), "quit_minus_retry": round(float(diff[f]), 3), "top_tokens": toks})
        print(f, round(float(diff[f]), 3), toks, flush=True)
    json.dump(out, open(d / "sae_replies.json", "w"), indent=1)


def vectors(d, K):
    z = load()
    a = json.load(open(d / "sae_analysis.json"))
    feats = a["top_features"][:K]
    v = np.zeros(z["W_dec"].shape[1], np.float32)
    for f in feats:                            # + = toward quitting
        w = z["W_dec"][f["feature"]]
        v += np.sign(f["auroc"] - 0.5) * w / np.linalg.norm(w)
    rng = np.random.default_rng(3)
    st = np.load(d / "states.npz")
    F = encode(z, st["acts"][:, list(st["layers"]).index(L)].astype(np.float32))
    pool = np.where((F > 0).mean(0) >= 0.05)[0]
    out = {"quit": v / np.linalg.norm(v)}
    for i, f in enumerate(rng.choice(pool, 4, replace=False)):
        out[f"rf{i}"] = z["W_dec"][f] / np.linalg.norm(z["W_dec"][f])
    np.savez(d / "sae_vecs.npz", **out)
    print("saved", d / "sae_vecs.npz", [f["feature"] for f in feats])


if __name__ == "__main__":
    d = HERE / sys.argv[2]
    {"analyze": lambda: analyze(d), "replies": lambda: replies(d), "vectors": lambda: vectors(d, int(sys.argv[3]))}[sys.argv[1]]()
