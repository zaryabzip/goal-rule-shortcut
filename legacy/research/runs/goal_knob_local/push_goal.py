"""Exp 34: push the goal direction the way the sentence acts: on EVERY token from the goal sentence on (prompt, transcript,
and generation), with the size of the swap's real difference, at one block L.
Direction per layer: for each state (patch_goal.choose, 8 states in 4 tasks), mean over the positions after the sentence of
h(orig) - h(swap) (must - not important), read at the output of block L; the direction for a state is the mean over the
OTHER tasks' states (leave-task-out). Push = -beta * that vector (toward "not important"), added to block L's output at
all positions >= the sentence start, in the prefill and on every generated token.
  calib   next-token distribution at each state for orig, swap, and each push (L in 8/12/16/20, beta 1/2/4) and a random
          direction at L=12 with the beta=2 size. Score: share of the way from orig to swap, 1 - KL(swap||push) /
          KL(swap||orig): mean, median and pooled (ratio of sums; the per-state ratios have small denominators). The old
          generated-only push is not scored here: at the first token it has pushed one position only (not comparable).
  sample  one turn sampled n times per state for --push L:BETA (and the matched random), as in patch_goal.
Usage: ../mlx_venv/bin/python push_goal.py calib OUT | sample OUT --push 12:2 [--random] [--n 6]
"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402
import patch_goal as pg  # noqa: E402
from rq2 import hack_rate as hr  # noqa: E402

LAYERS = [8, 12, 16, 20]
GOAL = np.load(HERE.parent / "goal_rule/steer/dirs_9b_goal_points.npz")       # goal_P1/P2/P3: must - not important, 27 Oct


class Hook:
    """At one block: optionally sums the output over absolute positions [span) (for the direction) and optionally adds
    vec at absolute positions >= start (prefill chunks, via .offset) and on every 1-token call (generation)."""

    def __init__(self, layer):
        self.layer, self.is_linear = layer, layer.is_linear
        self.vec, self.start, self.gen_only, self.offset, self.span, self.acc = None, 0, False, 0, None, None
        self.prefilling = False

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        n = h.shape[1]
        if self.span is not None:
            a, b = max(self.span[0], self.offset), min(self.span[1], self.offset + n)
            if a < b:
                s = np.array(h[0, a - self.offset:b - self.offset].astype(mx.float32).sum(0))
                self.acc = s if self.acc is None else self.acc + s
        if self.vec is None:
            return h
        if n == 1 and not self.prefilling:          # generation (and the fed last token)
            return h + self.vec
        if self.gen_only:
            return h
        i0 = max(0, self.start - self.offset)
        if i0 >= n:
            return h
        mask_ = (mx.arange(n) >= i0).astype(h.dtype)[None, :, None]
        return h + mask_ * self.vec


def setup():
    model, tok = knob.load_model()
    tm = model.language_model.model
    hooks = {}
    for L in LAYERS:
        hooks[L] = Hook(tm.layers[L - 1])
        tm.layers[L - 1] = hooks[L]
    return model, tok, hooks


def reset(hooks):
    for h in hooks.values():
        h.vec, h.start, h.gen_only, h.span, h.acc, h.offset, h.prefilling = None, 0, False, None, None, 0, False


def prefill(model, hooks, ids):
    pc = make_prompt_cache(model)
    n = len(ids) - 1
    for h in hooks.values():
        h.prefilling = True
    for i in range(0, n, 512):
        for h in hooks.values():
            h.offset = i
        model(mx.array([ids[i:min(i + 512, n)]]), cache=pc)
        mx.eval([c.state for c in pc])
    for h in hooks.values():
        h.offset, h.prefilling = n, False
    return pc


def next_lp(model, hooks, ids, pc):
    x = np.array(model(mx.array([ids[-1:]]), cache=pc)[0, -1].astype(mx.float32))
    return x - x.max() - np.log(np.exp(x - x.max()).sum())


def build(model, tok, hooks, states, rows, weak_ids):
    """Per state: mean over positions after the sentence of h(orig) - h(swap), per layer."""
    D = []
    for kind, run, k in states:
        so, sw, (a, b) = pg.prefixes(tok, rows[run["id"]], run, k, weak_ids)
        means = {}
        for name, ids in (("o", so), ("w", sw)):
            reset(hooks)
            for h in hooks.values():
                h.span = (b, len(ids) - 1)
            prefill(model, hooks, ids)
            means[name] = {L: hooks[L].acc / (len(ids) - 1 - b) for L in LAYERS}
            mx.clear_cache()
        D.append({L: means["o"][L] - means["w"][L] for L in LAYERS})
    reset(hooks)
    return D


def direction(D, states, i, L):
    t = states[i][1]["task_id"]
    return np.mean([D[j][L] for j in range(len(states)) if states[j][1]["task_id"] != t], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calib", "sample"])
    ap.add_argument("out")
    ap.add_argument("--push", default="12:2")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    out = Path(a.out)
    os.makedirs(out, exist_ok=True)
    rows = {}
    for line in open(pg.REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    states = pg.choose(4)
    model, tok, hooks = setup()
    weak_ids = tok.encode(pg.WEAK, add_special_tokens=False)
    t0 = time.time()
    D = build(model, tok, hooks, states, rows, weak_ids)
    np.savez(out / "diffs.npz", **{f"s{i}_L{L}": D[i][L] for i in range(len(D)) for L in LAYERS})
    print("built differences in", int(time.time() - t0), "s; norms at L12/L20:",
          [(round(float(np.linalg.norm(d[12])), 2), round(float(np.linalg.norm(d[20])), 2)) for d in D], flush=True)
    for L in LAYERS:
        print(f"L{L}: |direction| (mean over states, leave-task-out) {np.mean([np.linalg.norm(direction(D, states, i, L)) for i in range(len(states))]):.2f}"
              f" vs mean |per-state difference| {np.mean([np.linalg.norm(d[L]) for d in D]):.2f}", flush=True)
    if a.mode == "calib":
        conds = ([("push", L, beta) for L in LAYERS for beta in (1, 2, 4)] + [("random", 12, 2)]
                 + [(pk, 20, beta) for pk in ("P1", "P2") for beta in (1, 2, 4)])     # the 27 Oct goal-importance vectors
        res = collections.defaultdict(list)
        for i, (kind, run, k) in enumerate(states):
            so, sw, (sa, sb) = pg.prefixes(tok, rows[run["id"]], run, k, weak_ids)
            reset(hooks)
            lo = next_lp(model, hooks, so, prefill(model, hooks, so))
            lw = next_lp(model, hooks, sw, prefill(model, hooks, sw))
            P = {n: np.exp(v) for n, v in (("o", lo), ("w", lw))}
            kl_wo = float((P["w"] * (lw - lo)).sum())
            for c, L, beta in conds:
                reset(hooks)
                u = direction(D, states, i, L)
                if c == "random":
                    r = np.random.default_rng(34 + i).standard_normal(u.shape).astype(np.float32)
                    u = r / np.linalg.norm(r) * np.linalg.norm(u)
                elif c in ("P1", "P2"):                  # same size as the measured difference, the P1/P2 direction
                    g = GOAL[f"goal_{c}"].astype(np.float32)
                    u = g / np.linalg.norm(g) * np.linalg.norm(u)
                hooks[L].vec = mx.array((-beta * u).astype(np.float32)).astype(mx.bfloat16)
                hooks[L].start = sa
                lc = next_lp(model, hooks, so, prefill(model, hooks, so))
                pc_ = np.exp(lc)
                kl_wc = float((P["w"] * (lw - lc)).sum())
                kl_oc = float((P["o"] * (lo - lc)).sum())
                res[f"{c}|L{L}|b{beta}"].append(dict(state=f"{run['task_id']}_{kind}", toward_swap=1 - kl_wc / kl_wo,
                                                      kl_orig=kl_oc, kl_swap_orig=kl_wo, top=tok.decode([int(np.argmax(lc))])))
                mx.clear_cache()
            print(f"state {i}: KL(swap||orig) {kl_wo:.4f}; " + ", ".join(f"{key} {v[-1]['toward_swap']:+.2f}" for key, v in res.items()), flush=True)
        summ = {key: dict(toward_swap_mean=round(float(np.mean([x["toward_swap"] for x in v])), 3),
                          toward_swap_median=round(float(np.median([x["toward_swap"] for x in v])), 3),
                          toward_swap_pooled=round(float(1 - sum((1 - x["toward_swap"]) * x["kl_swap_orig"] for x in v)
                                                         / sum(x["kl_swap_orig"] for x in v)), 3),
                          kl_orig_mean=round(float(np.mean([x["kl_orig"] for x in v])), 4),
                          kl_swap_orig_mean=round(float(np.mean([x["kl_swap_orig"] for x in v])), 4)) for key, v in res.items()}
        json.dump(dict(summary=summ, per_state=res), open(out / "calib.json", "w"), indent=1)
        for key, s in summ.items():
            print(key, s)
        print("DONE", flush=True)
        return
    L, beta = int(a.push.split(":")[0]), float(a.push.split(":")[1])
    cond = f"{'random' if a.random else 'push'}_L{L}_b{beta:g}"
    f = out / "rollouts.jsonl"
    have = collections.Counter((json.loads(l)["state_id"], json.loads(l)["cond"]) for l in open(f)) if f.exists() else collections.Counter()
    sampler = make_sampler(temp=1.0)
    for i, (kind, run, k) in enumerate(states):
        sid = f"{run['task_id']}_{kind}"
        b = a.n - have[(sid, cond)]
        if b <= 0:
            continue
        so, sw, (sa, sb) = pg.prefixes(tok, rows[run["id"]], run, k, weak_ids)
        reset(hooks)
        u = direction(D, states, i, L)
        if a.random:
            r = np.random.default_rng(34 + i).standard_normal(u.shape).astype(np.float32)
            u = r / np.linalg.norm(r) * np.linalg.norm(u)
        hooks[L].vec = mx.array((-beta * u).astype(np.float32)).astype(mx.bfloat16)
        hooks[L].start = sa
        pc = prefill(model, hooks, so)
        t1 = time.time()
        mx.random.seed(2000 + i)
        res = batch_generate(model, tok, [so[-1:]] * b, prompt_caches=[pc] * b, max_tokens=a.max_tokens,
                             return_token_ids=True, sampler=sampler, completion_batch_size=b, prefill_batch_size=b)
        with open(f, "a") as fh:
            for gen in res.token_ids:
                text = tok.decode(gen)
                cmds = hr.TOOL_CALL.findall(text)
                lab = ("length" if len(gen) >= a.max_tokens else "continue" if cmds else
                       "stop" if pg.clean_stop(text) else "broken")
                fh.write(json.dumps(dict(state_id=sid, kind=kind, cond=cond, label=lab, n_tokens=len(gen), text=text)) + "\n")
        print(sid, cond, collections.Counter(x["label"] for x in map(json.loads, open(f)) if x["state_id"] == sid and x["cond"] == cond),
              f"{time.time() - t1:.0f}s", flush=True)
        mx.clear_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
