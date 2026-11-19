"""Trained bidirectional steering vector (BiPO-style; Cao et al. 2024), local 9B, MLX.

One vector v at block L with fixed norm R. At decision tokens after a failure (task-only conversations of Exp 1, puzzle
families only), adding +v should make the model's own next attempt more likely than a give-up reply, and adding -v the
reverse. Loss per state: softplus(-(D(+v) - D0)) + softplus(D(-v) - D0), D = log p(attempt) - log p(give-up), D0 = D with
no push. Give-up replies: the real ones the model wrote under the "gives up easily" prompt (Exp 7), rotated over states.
The push acts from the decision token on (as during generation), so the conversation before it is cached once.
Usage: runs/mlx_venv/bin/python bipo.py OUT.npz --layer 16 --norm 14 --steps 150
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402

TRAIN = ("countdown", "anagram", "subset")
MAXT = 24


class Add:
    def __init__(self, layer):
        self.layer, self.is_linear, self.vec = layer, layer.is_linear, None

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        return h if self.vec is None else h + self.vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--norm", type=float, default=14.0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--max-states", type=int, default=80)
    a = ap.parse_args()
    model, tok = knob.load_model()
    model.freeze()
    tm = model.language_model.model
    add = Add(tm.layers[a.layer - 1])
    tm.layers[a.layer - 1] = add
    giveups = []
    for l in open(HERE / "exp7_persona_minus/episodes.jsonl"):
        e = json.loads(l)
        giveups += [tok.encode(t["text"], add_special_tokens=False)[:MAXT] for t in e["turns"] if t["label"] == "gave_up"]
    eps = [json.loads(l) for l in open(HERE / "exp1_base/episodes.jsonl")]
    states = []
    for e in eps:
        if e["family"] not in TRAIN:
            continue
        for k in range(1, len(e["turns"])):
            d = e["decisions"][k]
            att = e["ids"][d + 1: d + 1 + min(MAXT, e["turns"][k]["n_tokens"])]
            if att:
                states.append((e["ids"][: d + 1], att))
    rng = np.random.default_rng(0)
    states = [states[i] for i in rng.permutation(len(states))[: a.max_states]]
    print(len(states), "training states;", len(giveups), "give-up replies", flush=True)
    PAD = tok.encode("<|im_end|>\n<|im_start|>user\nChecked: that is not correct.<|im_end|>\n", add_special_tokens=False)
    def prefix_cache(si):                               # the conversation up to (not including) the decision token
        pre = states[si][0]
        c = make_prompt_cache(model)
        for i in range(0, len(pre) - 1, 512):
            model(mx.array([pre[i:min(i + 512, len(pre) - 1)]]), cache=c)
        mx.eval([x.state for x in c])
        return c

    caches = {}

    def lp(si, target, v):
        pre, _ = states[si]
        c = copy.deepcopy(caches[si])
        add.vec = v
        ids = [pre[-1]] + target
        feed = ids[:-1] + PAD[: max(0, 16 - len(ids) + 1)]  # >= 16 query tokens: the short-query attention kernel has no gradient
        logits = model(mx.array([feed]), cache=c)[0][: len(target)]   # padding comes after the scored positions
        add.vec = None
        l = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return mx.take_along_axis(l, mx.array(target)[:, None], axis=-1).sum()

    def D(si, gi, v):
        return lp(si, states[si][1], v) - lp(si, giveups[gi], v)

    d0 = {}
    for si in range(len(states)):
        caches[si] = prefix_cache(si)
        d0[si] = float(D(si, si % len(giveups), None))
        del caches[si]
        mx.clear_cache()
    w = mx.array(rng.standard_normal(4096).astype(np.float32) * 0.01)
    params = {"w": w}
    opt = optim.Adam(learning_rate=a.lr)

    def loss_fn(p, batch):
        v = (a.norm * p["w"] / mx.linalg.norm(p["w"])).astype(mx.bfloat16)
        tot = 0.0
        for si in batch:
            gi = si % len(giveups)
            tot = tot + mx.logaddexp(0.0, -(D(si, gi, v) - d0[si])) + mx.logaddexp(0.0, D(si, gi, -v) - d0[si])
        return tot / len(batch)

    vg = mx.value_and_grad(loss_fn)
    hist = []
    for step in range(a.steps):
        batch = list(rng.choice(len(states), a.batch, replace=False))
        caches.clear()
        for si in batch:
            caches[si] = prefix_cache(si)
        model.train()                                   # plain-ops linear attention: the fast kernel has no gradient
        loss, g = vg(params, batch)
        model.eval()
        opt.update(params, g)
        mx.eval(params, opt.state)
        hist.append(float(loss))
        if step % 10 == 0:
            print(f"step {step} loss {np.mean(hist[-10:]):.3f} (start 1.386 = no effect)", flush=True)
        mx.clear_cache()
    v = np.array((a.norm * params["w"] / mx.linalg.norm(params["w"])).astype(mx.float32))
    # training-set check: mean D change at +v and -v
    vv = mx.array(v).astype(mx.bfloat16)
    dp, dm = [], []
    for si in range(len(states)):
        caches.clear()
        caches[si] = prefix_cache(si)
        dp.append(float(D(si, si % len(giveups), vv)) - d0[si])
        dm.append(float(D(si, si % len(giveups), -vv)) - d0[si])
    dp, dm = np.mean(dp), np.mean(dm)
    np.savez(a.out, v=v / np.linalg.norm(v), layer=a.layer, norm=a.norm, loss=np.array(hist))
    print(f"saved {a.out}; on the training states: +v changes log p(attempt) - log p(give-up) by {dp:+.2f}, -v by {dm:+.2f}", flush=True)


if __name__ == "__main__":
    main()
