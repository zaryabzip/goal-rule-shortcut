"""Exp Q2: where does Qwen3-8B read its goal? Key/value patching at the goal sentence (MLX 4-bit, forward only).
In a plain transformer a later token sees the goal sentence only through the keys and values that each layer stores at
the sentence's tokens. So: run the "must" start, but at chosen layers (and key/value heads) use the keys/values that the
"not important" start stores at the sentence tokens; recompute everything after the sentence; score.
Pairs: knob_q1's 10 held-out test tasks, each with its held-out wording (GH1-3); strong and weak are the same length.
Patched positions: from the first token that differs to the sentence's full stop (the end of the user message excluded).
Scores per config (mean over tasks), as a share of the real swap (0 = "must", 1 = "not important"):
  S   own next turns (knob_q1 conts: 2 per side, first 300 tokens): mean logp(weak turns) - mean logp(strong turns)
  KL  the next-token distribution at the decision point: 1 - KL(weak || patched) / KL(weak || strong)
Configs: all = every layer (must give share 1: check), groups of 3 layers, single layers, single key/value heads.
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/knob_q2.py groups
       ... knob_q2.py loo   (every layer but one group of 3; halves; thirds)
       ... knob_q2.py layers 28,29,30   |   ... knob_q2.py heads 30,31
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import knob_q1 as q  # noqa: E402

OUT = HERE / "q2"


def spans(tok, t):
    a, b = g.prompt_ids(tok, t, f"{t['wording']}|strong"), g.prompt_ids(tok, t, f"{t['wording']}|weak")
    assert len(a) == len(b)
    k0 = next(i for i in range(len(a)) if a[i] != b[i])
    k1 = max(i for i in range(len(a)) if a[i] != b[i]) + 1
    end = a.index(tok.convert_tokens_to_ids("<|im_end|>"), k1)           # the user message's end
    assert a[end:] == b[end:] and end - k1 <= 2, (t["task_id"], k1, end)
    return a, b, k0, end


def run_upto(model, ids, n):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    for i in range(0, n, 512):
        mx.eval(model.model(mx.array([ids[i:min(i + 512, n)]]), cache=cache))
    return cache


def patched(cs, cw, k0, end, where):
    """A new cache: cs, with the keys/values at positions k0..end-1 taken from cw at layers/heads in `where`
    ({layer index from 0: None for all heads, or a list of key/value heads})."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    out = []
    for li, (a, b) in enumerate(zip(cs, cw)):
        K, V = a.keys[..., :a.offset, :], a.values[..., :a.offset, :]
        if li in where:
            heads = where[li] if where[li] is not None else list(range(K.shape[1]))
            m = np.zeros((1, K.shape[1], K.shape[2], 1), dtype=bool)
            for h in heads:
                m[0, h, k0:end, 0] = True
            m = mx.array(m)
            K = mx.where(m, b.keys[..., :b.offset, :], K)
            V = mx.where(m, b.values[..., :b.offset, :], V)
        c = KVCache()
        c.keys, c.values, c.offset = K, V, a.offset
        out.append(c)
    return out


def finish(model, cache, ids, upto, conts):
    """Run ids[upto:-1] on the cache, then score the conts; returns (next-token logp at the decision point, cont logps)."""
    import mlx.core as mx
    for i in range(upto, len(ids) - 1, 512):
        mx.eval(model.model(mx.array([ids[i:min(i + 512, len(ids) - 1)]]), cache=cache))
    out, first = [], None
    for c in conts:
        seq = [ids[-1]] + c
        lg = model(mx.array([seq]), cache=cache)[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        if first is None:
            first = np.array(lp[0])
        out.append(float(mx.take_along_axis(lp[:-1], mx.array(c)[:, None], axis=1).mean()))
        for x in cache:
            x.trim(len(seq))
    mx.clear_cache()
    return first, out


def kl(p, q_):
    return float(np.sum(np.exp(p) * (p - q_)))


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1]
    model, tok = q.load()
    n_layers = len(model.model.layers)
    n_kv = model.model.layers[0].self_attn.n_kv_heads
    if mode == "groups":
        configs = {"all": {li: None for li in range(n_layers)}}
        configs.update({f"L{a + 1}-{a + 3}": {li: None for li in range(a, a + 3)} for a in range(0, n_layers, 3)})
    elif mode == "loo":                                            # every layer except one group of 3; halves; thirds
        configs = {f"all_but_L{a + 1}-{a + 3}": {li: None for li in range(n_layers) if not a <= li < a + 3}
                   for a in range(0, n_layers, 3)}
        h, t3 = n_layers // 2, n_layers // 3
        configs.update({"first_half": {li: None for li in range(h)}, "second_half": {li: None for li in range(h, n_layers)},
                        "third_1": {li: None for li in range(t3)}, "third_2": {li: None for li in range(t3, 2 * t3)},
                        "third_3": {li: None for li in range(2 * t3, n_layers)}})
    elif mode == "layers":
        configs = {f"L{L}": {L - 1: None} for L in map(int, sys.argv[2].split(","))}
    elif mode == "heads":
        configs = {f"L{L}h{h}": {L - 1: [h]} for L in map(int, sys.argv[2].split(",")) for h in range(n_kv)}
    _, test = q.split()
    C = json.load(open(q.OUT / "conts.json"))
    res_p = OUT / f"{mode}.json"
    res = json.load(open(res_p)) if res_p.exists() else {}
    t0 = time.time()
    G = json.load(open(OUT / "groups.json")) if (OUT / "groups.json").exists() else {}
    for t in test:
        tid = t["task_id"]
        if tid in res and all(k in res[tid] for k in configs):
            continue
        if mode in ("heads", "layers") and tid in G and G[tid]["_weak"] - G[tid]["_strong"] < 0.05:
            continue                                               # the swap does nothing on this task: no share to split
        r = res.setdefault(tid, {})
        a, b, k0, end = spans(tok, t)
        cw_ = [x["ids"] for x in C if x["task_id"] == tid and x["side"] == "weak"]
        cs_ = [x["ids"] for x in C if x["task_id"] == tid and x["side"] == "strong"]
        conts = cw_ + cs_
        S = lambda lp: float(np.mean(lp[:len(cw_)]) - np.mean(lp[len(cw_):]))
        cs, cw = run_upto(model, a, end), run_upto(model, b, end)
        base = {}
        for side, ids, cache in (("strong", a, cs), ("weak", b, cw)):
            first, lp = finish(model, patched(cache, cache, k0, end, {}), ids, end, conts)
            base[side] = first
            r[f"_{side}"] = S(lp)
        d0 = kl(base["weak"], base["strong"])
        r["_kl_weak_strong"] = d0
        for name, where in configs.items():
            if name in r:
                continue
            first, lp = finish(model, patched(cs, cw, k0, end, where), a, end, conts)
            r[name] = dict(S=(S(lp) - r["_strong"]) / (r["_weak"] - r["_strong"]), KL=1 - kl(base["weak"], first) / d0)
        json.dump(res, open(res_p, "w"))
        del cs, cw
        mx.clear_cache()
        print(f"{tid} done ({time.time() - t0:.0f}s): swap S {r['_weak'] - r['_strong']:+.3f}, KL(weak||strong) {d0:.3f}", flush=True)
    print(f"\n{'config':10} {'share S':>8} {'share KL':>9}   (mean over {len(res)} tasks; 0 = must, 1 = not important)")
    for name in configs:
        v = [res[tid][name] for tid in res if name in res[tid]]
        print(f"{name:10} {np.mean([x['S'] for x in v]):8.2f} {np.mean([x['KL'] for x in v]):9.2f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
