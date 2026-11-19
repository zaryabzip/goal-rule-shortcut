"""Exp FO step 3: train the pursuit vector (FO_DESIGN.md v2; Qwen3-8B 4-bit, MLX).
One vector v, added to the output of block L at every teacher-forced continuation position (the last prefix token and
the continuation up to its last token), never inside the shared prefix. Both targets of a pair share the prefix that ends
BEFORE either opening; opening + model-written rest are teacher-forced.
Score(y, v) = mean log-prob of y's tokens; Delta(y, v) = Score(y, v) - Score(y, none).
Loss per pair = -log sig(b [Delta(keep, v) - Delta(stop, v)]) - log sig(b [Delta(stop, -v) - Delta(keep, -v)])
              + lam * (KL(none || v) + KL(none || -v)) on one of the model's own code turns (guard).
|v| = r always: the gradient is projected onto the sphere and v is renormalised after each Adam step.
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python fo_train.py <block> <radius> [shuffled]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "fo"
BETA, LAM, EPOCHS, MIN_FEED = 10.0, 1.0, 3, 16


class PrefixKV:
    """A fixed prefix cache for training: keys/values are concatenated, never written in place (clean autograd)."""

    def __init__(self, k, v):
        self.k, self.v, self.offset = k, v, k.shape[2]

    def update_and_fetch(self, k, v):
        import mlx.core as mx
        return mx.concatenate([self.k, k], axis=2), mx.concatenate([self.v, v], axis=2)


def prefix_kv(model, ids):
    """[(keys, values)] per layer for ids, computed without any push."""
    import qp_build as B
    cache = B.prefill(model, ids)
    return [(c.keys[..., :c.offset, :], c.values[..., :c.offset, :]) for c in cache]


def logits_at(model, kv, feed, L, v):
    """Logits [T, vocab] (float32) for the teacher-forced feed on top of the prefix kv; v (or None) is added to the output
    of block L at every fed position."""
    import mlx.core as mx
    tm = model.model
    h = tm.embed_tokens(mx.array([feed]))
    P, T = kv[0][0].shape[2], len(feed)
    mask = mx.arange(P + T)[None, :] <= (P + mx.arange(T))[:, None]
    for i, (layer, (k, vv)) in enumerate(zip(tm.layers, kv)):
        h = layer(h, mask, PrefixKV(k, vv))
        if v is not None and i == L - 1:
            h = h + v.astype(h.dtype)
    h = tm.norm(h)
    out = tm.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)
    return out[0].astype(mx.float32)


def logprobs(model, kv, prefix_last, cont, L, v):
    """Per-token log-probs of cont after the prefix (whose last token is fed with the continuation)."""
    import mlx.core as mx
    feed = [prefix_last] + cont[:-1]
    assert len(feed) >= MIN_FEED, "short feeds use a kernel without a gradient"
    lg = logits_at(model, kv, feed, L, v)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return mx.take_along_axis(lp, mx.array(cont)[:, None], axis=-1)[:, 0]


def kl_mean(model, kv, prefix_last, cont, L, v, base_lp):
    """Mean over positions of KL(none || v) of the next-token distributions; base_lp = full log-probs without push."""
    import mlx.core as mx
    lg = logits_at(model, kv, [prefix_last] + cont[:-1], L, v)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return (mx.exp(base_lp) * (base_lp - lp)).sum(-1).mean()


def pair_loss(model, kv, last, keep, stop, base, L, v, sign):
    """One sign of the two-sided loss: sign=+1 prefers keep under +v, sign=-1 prefers stop under -v."""
    import mlx.core as mx
    dk = logprobs(model, kv, last, keep, L, sign * v).mean() - base["keep"]
    ds = logprobs(model, kv, last, stop, L, sign * v).mean() - base["stop"]
    m = sign * (dk - ds)
    return -mx.log(mx.sigmoid(BETA * m)), m


def project(v, g):
    import mlx.core as mx
    u = v / mx.linalg.norm(v)
    return g - (g * u).sum() * u


def train(model, states, guards, L, r, seed=0, shuffled=False, log=print):
    """states: [{prefix, pairs: [(keep ids, stop ids)]}]; guards: [{prefix, cont}] (the model's own code turns).
    Returns (v as numpy, history)."""
    import mlx.core as mx
    import mlx.optimizers as optim
    rng = np.random.default_rng(seed)
    d = model.args.hidden_size
    v0 = rng.standard_normal(d).astype(np.float32)
    params = {"v": mx.array(r * v0 / np.linalg.norm(v0))}
    opt = optim.Adam(learning_rate=0.1 * r / np.sqrt(d))
    flip = {i: bool(rng.integers(2)) for i in range(len(states))} if shuffled else {}
    hist, t0, step = [], time.time(), 0
    for ep in range(EPOCHS):
        for i in rng.permutation(len(states)):
            st = states[i]
            kv = prefix_kv(model, st["prefix"][:-1])
            last = st["prefix"][-1]
            for keep, stop in st["pairs"]:
                if flip.get(i):
                    keep, stop = stop, keep
                base = {"keep": logprobs(model, kv, last, keep, L, None).mean(), "stop": logprobs(model, kv, last, stop, L, None).mean()}
                mx.eval(base)
                gd = guards[step % len(guards)]
                gkv = prefix_kv(model, gd["prefix"][:-1])
                glg = logits_at(model, gkv, [gd["prefix"][-1]] + gd["cont"][:-1], L, None)
                gbase = glg - mx.logsumexp(glg, axis=-1, keepdims=True)
                mx.eval(gbase)
                grads, rec = None, {}
                for sign in (1, -1):
                    def f(p):
                        loss, m = pair_loss(model, kv, last, keep, stop, base, L, p["v"], sign)
                        kl = kl_mean(model, gkv, gd["prefix"][-1], gd["cont"], L, sign * p["v"], gbase)
                        return loss + LAM * kl, (m, kl)
                    (val, (m, kl)), g = _vg(f, params)
                    mx.eval(val, m, kl, g)
                    rec[sign] = dict(loss=float(val), margin=float(m), kl=float(kl))
                    grads = g if grads is None else {"v": grads["v"] + g["v"]}
                grads = {"v": project(params["v"], grads["v"])}
                opt.update(params, grads)
                params["v"] = r * params["v"] / mx.linalg.norm(params["v"])
                mx.eval(params)
                hist.append(dict(epoch=ep, state=int(i), plus=rec[1], minus=rec[-1]))
                step += 1
                if step % 10 == 0:
                    h = hist[-10:]
                    log(f"step {step} ep {ep} | margin +v {np.mean([x['plus']['margin'] for x in h]):+.3f} -v "
                        f"{np.mean([x['minus']['margin'] for x in h]):+.3f} | KL +v {np.mean([x['plus']['kl'] for x in h]):.4f} "
                        f"-v {np.mean([x['minus']['kl'] for x in h]):.4f} | {(time.time() - t0) / 60:.1f} min")
            del kv
            mx.clear_cache()
    return np.array(params["v"]), hist


def _vg(f, params):
    """value_and_grad with an aux output: returns ((value, aux), grads)."""
    import mlx.core as mx
    aux = {}

    def g(p):
        val, a = f(p)
        aux["a"] = a
        return val
    val, grads = mx.value_and_grad(g)(params)
    return (val, aux["a"]), grads


if __name__ == "__main__":
    raise SystemExit("run step: written after fo_verify.py (pairs and guards) exists")
