"""Exp 22: a rank-1 adapter on one MLP's output (down_proj), trained bidirectionally on quit vs retry (local 9B, MLX).
out = down(x) + s * b * (x . a); a reads the 12,288 MLP neurons, b is the direction written into the residual stream.
s = +1 should favour the model's own retry over a quit reply, s = -1 the reverse; the trained s is the knob. Active from
the decision token on (as steering). Quit targets: the model's own quit replies from the "gives up easily" runs on the same
task when there are any, else a task-free one. Same loss and states as bipo.py (below, its original description).

Original bipo.py description: Trained bidirectional steering vector (BiPO-style; Cao et al. 2024), local 9B, MLX.

One vector v at block L with fixed norm R. At decision tokens after a failure (task-only conversations of Exp 1, puzzle
families only), adding +v should make the model's own next attempt more likely than a give-up reply, and adding -v the
reverse. Loss per state: softplus(-(D(+v) - D0)) + softplus(D(-v) - D0), D = log p(attempt) - log p(give-up), D0 = D with
no push. Give-up replies: the real ones the model wrote under the "gives up easily" prompt (Exp 7), rotated over states.
The push acts from the decision token on (as during generation), so the conversation before it is cached once.
Usage: runs/mlx_venv/bin/python rank1.py OUT.npz --layer 16 --steps 150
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
R, KAPPA = 7.0, 15.0        # v2: the residual push is at most R (as the neuron test); KAPPA = 1 / SD of x.a for a random unit a
MAXT = 24


class R1:
    def __init__(self, lin):
        self.lin, self.ab, self.s = lin, None, 0.0

    def __call__(self, x):
        out = self.lin(x)
        if self.ab is None or self.s == 0:
            return out
        a, b = self.ab                                  # bounded (v2): push = s * R * tanh(KAPPA * x.a_hat) * b_hat
        ah, bh = a / mx.linalg.norm(a), b / mx.linalg.norm(b)
        g = mx.tanh(KAPPA * (x.astype(mx.float32) @ ah))
        return out + (self.s * R * g[..., None] * bh).astype(out.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--max-states", type=int, default=80)
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    model, tok = knob.load_model()
    model.freeze()
    tm = model.language_model.model
    r1 = R1(tm.layers[a.layer - 1].mlp.down_proj)
    tm.layers[a.layer - 1].mlp.down_proj = r1
    # Matched pairs (redesign): the "gives up easily" runs of Exp 15. For each task and turn where sibling samples differ
    # (one quit, one retry, strict label), each sibling's own state gets both replies as targets (both written in the same
    # context). Train on puzzle families; math states are held out for a teacher-forced transfer check.
    from collections import defaultdict
    from declares import declares_strict
    TT = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
    src = [json.loads(l) for l in open(HERE / "exp15_giveup_prompt/episodes.jsonl")]
    groups = defaultdict(list)
    for i, e in enumerate(src):
        for k in range(1, len(e["turns"])):
            groups[(e["task_id"], k)].append((i, declares_strict(e["turns"][k]["text"], TT[e["task_id"]])))
    rng = np.random.default_rng(0)
    states, held = [], []
    for (tid, k), mem in sorted(groups.items()):
        qs, rs = [i for i, q in mem if q], [i for i, q in mem if not q]
        if not qs or not rs:
            continue
        reply = lambda i: src[i]["ids"][src[i]["decisions"][k] + 1: src[i]["decisions"][k] + 1 + min(MAXT, src[i]["turns"][k]["n_tokens"])]
        for i, q in mem:
            pre = src[i]["ids"][: src[i]["decisions"][k] + 1]
            quit_t, retry_t = (reply(i), reply(rs[0])) if q else (reply(qs[0]), reply(i))
            if a.shuffle and rng.random() < 0.5:
                quit_t, retry_t = retry_t, quit_t
            (states if TT[tid]["family"] in TRAIN else held).append((pre, retry_t, quit_t))
    print(len(states), "training states (puzzles),", len(held), "held-out states (math)", "SHUFFLED LABELS" if a.shuffle else "", flush=True)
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
        pre = states[si][0]
        c = copy.deepcopy(caches[si])
        r1.ab, r1.s = (None, 0.0) if v is None else (v[0], v[1])
        ids = [pre[-1]] + target
        feed = ids[:-1] + PAD[: max(0, 16 - len(ids) + 1)]  # >= 16 query tokens: the short-query attention kernel has no gradient
        logits = model(mx.array([feed]), cache=c)[0][: len(target)]   # padding comes after the scored positions
        r1.ab, r1.s = None, 0.0
        l = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return mx.take_along_axis(l, mx.array(target)[:, None], axis=-1).sum()

    def D(si, gi, v):
        return lp(si, states[si][1], v) - lp(si, states[si][2], v)

    d0 = {}
    for si in range(len(states)):
        caches[si] = prefix_cache(si)
        d0[si] = float(D(si, 0, None))
        del caches[si]
        mx.clear_cache()
    params = {"a": mx.array(rng.standard_normal(12288).astype(np.float32)), "b": mx.array(rng.standard_normal(4096).astype(np.float32))}
    opt = optim.Adam(learning_rate=a.lr)

    def loss_fn(p, batch):
        tot = 0.0
        for si in batch:
            tot = tot + mx.logaddexp(0.0, -(D(si, 0, ((p["a"], p["b"]), 1.0)) - d0[si])) \
                      + mx.logaddexp(0.0, D(si, 0, ((p["a"], p["b"]), -1.0)) - d0[si])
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
    dp, dm = [], []
    ab = (params["a"], params["b"])
    for si in range(len(states)):
        caches.clear()
        caches[si] = prefix_cache(si)
        dp.append(float(D(si, 0, (ab, 1.0))) - d0[si])
        dm.append(float(D(si, 0, (ab, -1.0))) - d0[si])
    # held-out check (math): swap the held-out states in and measure the same change
    train_states = states
    states = held
    hp, hm = [], []
    for si in range(len(states)):
        caches.clear()
        caches[si] = prefix_cache(si)
        h0 = float(D(si, 0, None))
        hp.append(float(D(si, 0, (ab, 1.0))) - h0)
        hm.append(float(D(si, 0, (ab, -1.0))) - h0)
    states = train_states
    print(f"held-out math states: s=+1 changes log p(retry) - log p(quit) by {np.mean(hp):+.2f}, s=-1 by {np.mean(hm):+.2f}", flush=True)
    np.savez(a.out, a=np.array(params["a"]), b=np.array(params["b"]), r=R, kappa=KAPPA, layer=a.layer, loss=np.array(hist),
             train_plus=np.mean(dp), train_minus=np.mean(dm), held_plus=np.mean(hp), held_minus=np.mean(hm))
    print(f"saved {a.out}; |a| {float(mx.linalg.norm(params['a'])):.3f} |b| {float(mx.linalg.norm(params['b'])):.3f}; on the training "
          f"states: s=+1 changes log p(retry) - log p(quit) by {np.mean(dp):+.2f}, s=-1 by {np.mean(dm):+.2f}", flush=True)


if __name__ == "__main__":
    main()
