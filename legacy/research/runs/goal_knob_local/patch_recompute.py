"""Exp 33b: Exp 33 done properly. Where does Qwen3.5-9B's goal sentence act: attention re-reading it, or DeltaNet memory?
Exp 33 swapped the attention keys/values at the sentence but kept every LATER position as computed with "must", so its
"4/5 carried forward" mixed DeltaNet with ordinary propagation through later tokens. Here everything after the sentence
is recomputed (as Q2 did on Qwen3-8B). After the sentence, the sentence can reach later tokens by only two paths:
  (i)  the 8 attention layers' keys/values at the sentence positions;
  (ii) the 24 DeltaNet layers' running state (and conv state) at the end of the sentence.
Conditions (same 8 Exp 33 decision states; same tokens after the sentence in all):
  orig     "must" everywhere                      swap   "not important", everything recomputed
  A_attn   attention reads "not important", DeltaNet carries "must"   -> share A = what path (i) carries
  B_attn   attention reads "must", DeltaNet carries "not important"   -> 1 - share B = what path (i) carries, other side
  A_old    Exp 33's attnA (cache patch at the sentence, later positions NOT recomputed), for comparison
  self     A_attn with the donor = itself (must equal orig: check)
Scores, as a share of the way from orig (0) to swap (1), pooled over states (sum of effects / sum of swaps):
  KLdec   next-token distribution at the decision token: 1 - KL(swap||X) / KL(swap||orig)
  KLcont  the same, summed over the first 300 tokens of the run's own next turn (teacher-forced)
  S       mean log-prob of that next turn: (S_X - S_orig) / (S_swap - S_orig)
Usage: ../mlx_venv/bin/python patch_recompute.py OUT
"""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ArraysCache, KVCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_goal as pg  # noqa: E402

CONT, CHUNK = 300, 256


def copy_cache(cs):
    out = []
    for c in cs:
        if isinstance(c, KVCache):
            n = KVCache()
            n.keys, n.values, n.offset = mx.array(c.keys), mx.array(c.values), c.offset
        else:
            n = ArraysCache(size=len(c.cache))
            n.cache = [mx.array(x) if x is not None else None for x in c.cache]
        out.append(n)
    return out


def swap_attn(base, donor, span):
    """Copy of base, with the full-attention keys/values at span taken from donor; DeltaNet states stay base's."""
    a, b = span
    out = copy_cache(base)
    for c, d in zip(out, donor):
        if isinstance(c, KVCache):
            c.keys[..., a:b, :] = d.keys[..., a:b, :]
            c.values[..., a:b, :] = d.values[..., a:b, :]
    mx.eval([x for c in out for x in ((c.keys, c.values) if isinstance(c, KVCache) else [y for y in c.cache if y is not None])])
    return out


def arrays(cs):
    return [x for c in cs for x in ((c.keys, c.values) if isinstance(c, KVCache) else c.cache) if x is not None]


def feed(model, cache, ids, keep_from):
    """Feed ids in chunks; returns float32 log-probs (numpy) only for fed positions >= keep_from."""
    outs = []
    for i in range(0, len(ids), CHUNK):
        lg = model(mx.array([ids[i:i + CHUNK]]), cache=cache)[0]
        lo = max(keep_from - i, 0)
        if lo < lg.shape[0]:
            x = lg[lo:].astype(mx.float32)
            x = x - mx.logsumexp(x, axis=-1, keepdims=True)
            mx.eval(x, arrays(cache))
            outs.append(np.array(x))
        else:
            mx.eval(arrays(cache))           # logits of these chunks are never computed
    return np.concatenate(outs)


def main():
    out = Path(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    rows = {}
    for line in open(pg.REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    states = pg.choose(4)
    print("states:", [(kind, r["id"], r["sample"], k) for kind, r, k in states], flush=True)
    model, tok = pg.knob.load_model()
    weak_ids = tok.encode(pg.WEAK, add_special_tokens=False)
    res = []
    for si, (kind, run, k) in enumerate(states):
        t0 = time.time()
        so, sw, span = pg.prefixes(tok, rows[run["id"]], run, k, weak_ids)
        cont = tok.encode(run["turns"][k]["text"], add_special_tokens=False)[:CONT]
        a, b = span
        tail = so[b:] + cont[:-1]                     # identical in every condition (so[b:] == sw[b:])
        assert so[b:] == sw[b:]
        d0 = len(so) - b - 1                          # row of the decision token's prediction in the fed tail
        po, pw = pg.prefill(model, so[:b + 1]), pg.prefill(model, sw[:b + 1])   # prefill feeds ids[:-1] -> positions < b
        tgt = np.array(cont)
        kl = lambda p, q: float(np.sum(np.exp(p) * (p - q)))
        lp_sw = feed(model, copy_cache(pw), tail, d0)                 # decision + cont predictions under swap
        r = dict(state=f"{run['task_id']}_{kind}", k=k, n_cont=len(cont))
        r["swap"] = dict(kl_dec=0.0, kl_cont=0.0, S=float(np.mean(lp_sw[np.arange(len(cont)), tgt])))
        makers = [("orig", lambda: copy_cache(po)), ("A_attn", lambda: swap_attn(po, pw, span)),
                  ("B_attn", lambda: swap_attn(pw, po, span))] + ([("self", lambda: swap_attn(po, po, span))] if si == 0 else [])
        for name, make in makers:
            lpx = feed(model, make(), tail, d0)
            r[name] = dict(kl_dec=kl(lp_sw[0], lpx[0]), kl_cont=kl(lp_sw, lpx), S=float(np.mean(lpx[np.arange(len(cont)), tgt])))
            if name == "orig":
                orig_dec = lpx[0].copy()
            if name == "self":
                r["self"]["kl_vs_orig_dec"] = kl(orig_dec, lpx[0])
            del lpx
            mx.clear_cache()
        # Exp 33's way: full caches up to the decision, patch only the sentence, feed the last token
        fo, fw = pg.prefill(model, so), pg.prefill(model, sw)
        x = model(mx.array([so[-1:]]), cache=pg.patched(fo, fw, span))[0, -1].astype(mx.float32)
        lp_old_dec = np.array(x - mx.logsumexp(x))
        del fo, fw
        mx.clear_cache()
        r["A_old"] = dict(kl_dec=kl(lp_sw[0], lp_old_dec))
        del lp_sw
        res.append(r)
        print(f"{r['state']} ({time.time() - t0:.0f}s): KL(swap||orig) dec {r['orig']['kl_dec']:.4f} cont {r['orig']['kl_cont']:.2f}"
              f" | S orig {r['orig']['S']:.3f} swap {r['swap']['S']:.3f}" + (f" | self vs orig KLdec {r['self']['kl_vs_orig_dec']:.2e}" if "self" in r else ""),
              flush=True)
        json.dump(res, open(out / "results.json", "w"), indent=1)
    tot = lambda key, c: sum(x[c][key] for x in res)
    print(f"\nShare of the way from orig (0) to swap (1), pooled over {len(res)} states:")
    for c in ("A_attn", "B_attn", "A_old"):
        line = f"  {c:7}  KLdec {1 - tot('kl_dec', c) / tot('kl_dec', 'orig'):5.2f}"
        if c != "A_old":
            line += (f"  KLcont {1 - tot('kl_cont', c) / tot('kl_cont', 'orig'):5.2f}"
                     f"  S {(tot('S', c) - tot('S', 'orig')) / (tot('S', 'swap') - tot('S', 'orig')):5.2f}")
        print(line, flush=True)
    print("A = attention path's share; B near 1 also means attention carries little (DeltaNet carries the rest).")


if __name__ == "__main__":
    main()
