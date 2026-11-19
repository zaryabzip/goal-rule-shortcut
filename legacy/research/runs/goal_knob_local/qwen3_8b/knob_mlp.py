"""Exp QM: do MLPs carry the goal into the choice? (Qwen3-8B 4-bit, forward only.) User: "what about looking at the MLP".
Q2: attention in blocks 19-36 reads the goal sentence into the later tokens. Here: in the "must" run, replace the MLP
outputs of a group of blocks, at every token after the goal sentence (the transcript and the model's own next turn), with
those of the "not important" run on the same tokens; everything else is recomputed. Score as in Q2: the share of the
sentence's effect on the model's own next turns (S), pooled over tasks (sum of effects / sum of swaps).
Configs: all 36 MLPs, and groups of 6 blocks. Not 1.0 for "all": the model's own turn still reads the "must" sentence
through attention; the share is what flows through MLP outputs.
Tasks: knob_q1's held-out tasks x held-out wordings with a real swap (Q2: swap > 0.05); its own turns (conts.json).
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/knob_mlp.py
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
import knob_q2 as q2  # noqa: E402

OUT = HERE / "qm"


class MLPSwap:
    """Wraps a block's MLP. mode "record": keep its output from position `start` on; "patch": put the kept output there."""

    def __init__(self, mlp):
        self.mlp, self.mode, self.store, self.start = mlp, None, None, None

    def __call__(self, x):
        import mlx.core as mx
        y = self.mlp(x)
        if self.mode == "record":
            self.store = y[:, self.start:]
        elif self.mode == "patch":
            y = mx.concatenate([y[:, :self.start], self.store.astype(y.dtype)], axis=1)
        return y


def cont_logp(model, prefix, cont):
    """Mean logp per token of cont after prefix (one full forward; output scores only at the cont's positions)."""
    import mlx.core as mx
    h = model.model(mx.array([prefix + cont]))
    lg = model.lm_head(h[:, len(prefix) - 1:-1])[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    v = mx.take_along_axis(lp, mx.array(cont)[:, None], axis=1).mean()
    mx.eval(v)
    return float(v)


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    model, tok = q.load()
    W = []
    for layer in model.model.layers:
        if not isinstance(layer.mlp, MLPSwap):
            layer.mlp = MLPSwap(layer.mlp)
        W.append(layer.mlp)
    n = len(W)
    configs = {"all": list(range(n))}
    configs.update({f"L{a + 1}-{a + 6}": list(range(a, a + 6)) for a in range(0, n, 6)})
    _, test = q.split()
    G = json.load(open(q2.OUT / "groups.json"))
    test = [t for t in test if G[t["task_id"]]["_weak"] - G[t["task_id"]]["_strong"] > 0.05]
    C = json.load(open(q.OUT / "conts.json"))
    res_p = OUT / "mlp.json"
    res = json.load(open(res_p)) if res_p.exists() else {}
    t0 = time.time()
    for t in test:
        tid = t["task_id"]
        if tid in res and all(k in res[tid] for k in configs):
            continue
        a, b, k0, end = q2.spans(tok, t)
        cw = [x["ids"] for x in C if x["task_id"] == tid and x["side"] == "weak"]
        cs = [x["ids"] for x in C if x["task_id"] == tid and x["side"] == "strong"]
        lp = {"none": [], "weak": []}
        lp.update({k: [] for k in configs})
        for cont in cw + cs:
            for w in W:                                            # the "not important" run: record every MLP from `end` on
                w.mode, w.start = "record", end
            lp["weak"].append(cont_logp(model, b, cont))
            mx.eval([w.store for w in W])
            for w in W:
                w.mode = None
            lp["none"].append(cont_logp(model, a, cont))
            for name, idx in configs.items():
                for i in idx:
                    W[i].mode = "patch"
                lp[name].append(cont_logp(model, a, cont))
                for i in idx:
                    W[i].mode = None
            for w in W:
                w.store = None
            mx.clear_cache()
        S = {k: float(np.mean(v[:len(cw)]) - np.mean(v[len(cw):])) for k, v in lp.items()}
        res[tid] = {"_strong": S["none"], "_weak": S["weak"], **{k: S[k] for k in configs}}
        json.dump(res, open(res_p, "w"))
        print(f"{tid} done ({time.time() - t0:.0f}s): swap {S['weak'] - S['none']:+.3f}", flush=True)
    d = {tid: r["_weak"] - r["_strong"] for tid, r in res.items()}
    print(f"\n{'MLP outputs swapped':20} {'pooled share':>13}   ({len(res)} tasks; 0 = must, 1 = not important)")
    for name in configs:
        share = sum(res[tid][name] - res[tid]["_strong"] for tid in res) / sum(d.values())
        print(f"{name:20} {share:13.2f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
