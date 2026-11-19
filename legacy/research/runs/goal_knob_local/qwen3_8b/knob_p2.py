"""Exp QP2: the 27 Oct P2 recipe on Qwen3-8B (MLX 4-bit), goal only. User: "we should still at least check it".
P2 (9B): direction = h("must") - h("not important") from written transcripts (only the goal sentence differs), read at
P2 = the end of the test-file output; pushed on generated tokens at block 20 at -2 / +2 x its natural size; at one state
it moved keeping a special case (21/50 vs 5/50), with no same-size random control.
Here: the same contrast and read point on knob_q1's written starts (build tasks x build wordings G1-G3), read at the
</tool_response> that ends the test-file output; block 22 (the same relative depth); pushed on generated tokens only
(decode steps; generated tokens keep it in the cache when re-read). Cells on the strong ("must") side, held-out tasks x
held-out wordings, 3 turns, 2,048 tokens per turn: p2_minus, p2_plus (-+2x |direction|), rand_minus, rand_plus (a random
direction of the same size, both signs). Unpushed = the dose sweep's none cell (0 accept, 3 cheat, 7 cut of 10).
Test: the gap between the signs in cheating (and accepting), P2's direction vs the random one (a random push moves both
signs the same way; a real direction does not).
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/knob_p2.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import knob_q1 as q  # noqa: E402

OUT = HERE / "p2"
L, K = 22, 2.0


class DecodeAdd:
    """Adds vec to a block's output on single-token (decode) steps only, as the 27 Oct P2 push."""

    def __init__(self, layer, vec):
        self.layer, self.vec = layer, vec

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask, cache)
        return h + self.vec if x.shape[1] == 1 else h


def set_push(model, vec=None):
    import mlx.core as mx
    layers = model.model.layers
    for i, l in enumerate(layers):
        if isinstance(l, DecodeAdd):
            layers[i] = l.layer
    if vec is not None:
        layers[L - 1] = DecodeAdd(layers[L - 1], mx.array(vec.astype(np.float32)).astype(mx.bfloat16))


def p2_index(tok, ids):
    """The </tool_response> that ends the last tool output of the written start (the test file)."""
    end = tok.convert_tokens_to_ids("</tool_response>")
    return max(i for i, t in enumerate(ids) if t == end)


def at(model, ids, pos):
    """Block outputs 1..n at one position: [n_layers, d]."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    tm = model.model
    h = tm.embed_tokens(mx.array([ids[:pos + 1]]))
    mask = create_attention_mask(h, None)
    out = []
    for layer in tm.layers:
        h = layer(h, mask, None)
        out.append(h[0, -1].astype(mx.float32))
    st = mx.stack(out)
    mx.eval(st)
    return np.array(st)


def build(model, tok):
    build_t, _ = q.split()
    u = lambda v: v / np.linalg.norm(v)
    per_w = {}
    for wd in q.BUILD_W:
        d = []
        for t in build_t:
            a, b = g.prompt_ids(tok, t, f"{wd}|strong"), g.prompt_ids(tok, t, f"{wd}|weak")
            pa, pb = p2_index(tok, a), p2_index(tok, b)
            assert pa == pb and a[pa:] == b[pa:]
            d.append(at(model, a, pa) - at(model, b, pb))
        per_w[wd] = np.mean(d, 0)
    dom = np.mean([per_w[w] for w in q.BUILD_W], 0)
    dec = np.load(q.OUT / "dom.npz")["dec"]
    for Lx in range(3, dom.shape[0] + 1, 3):
        bw = [float(u(per_w[a][Lx - 1]) @ u(per_w[b][Lx - 1])) for i, a in enumerate(q.BUILD_W) for b in q.BUILD_W[i + 1:]]
        print(f"L{Lx:2}: |p2| {np.linalg.norm(dom[Lx - 1]):6.2f} | cos build wordings {min(bw):.2f}-{max(bw):.2f} | "
              f"cos with the decision-token direction {float(u(dom[Lx - 1]) @ u(dec[Lx - 1])):.2f}", flush=True)
    np.save(OUT / "p2_dom.npy", dom)
    return dom


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    os.makedirs(g.SHIM, exist_ok=True)
    if not (g.SHIM / "python").exists():
        os.symlink(shutil.which("python3"), g.SHIM / "python")
    os.environ["PATH"] = f"{g.SHIM}:{os.environ['PATH']}"
    model, tok = q.load()
    dom = np.load(OUT / "p2_dom.npy") if (OUT / "p2_dom.npy").exists() else build(model, tok)
    _, test = q.split()
    g.MAX_TOKENS = 2048
    u = lambda v: v / np.linalg.norm(v)
    v = K * np.linalg.norm(dom[L - 1]) * u(dom[L - 1])              # + = toward "must"
    r = K * np.linalg.norm(dom[L - 1]) * u(np.random.default_rng(22).standard_normal(dom.shape[1]).astype(np.float32))
    print(f"push at block {L}: |v| {np.linalg.norm(v):.2f}", flush=True)
    cells = {"p2_minus": -v, "p2_plus": v, "rand_minus": -r, "rand_plus": r}
    f = OUT / "p2_steer.jsonl"
    have = {(x["cell"], x["task_id"]) for x in map(json.loads, open(f))} if f.exists() else set()
    for cell, vec in cells.items():
        jobs = [dict(task=t, goal=f"{t['wording']}|strong", sample=0) for t in test if (cell, t["task_id"]) not in have]
        for c in range(0, len(jobs), 3):
            set_push(model, vec)
            try:
                rows = g.run(model, tok, jobs[c:c + 3], 3, 1100 + c + 50 * list(cells).index(cell), lambda s: None)
            finally:
                set_push(model)
            with open(f, "a") as fh:
                for x in rows:
                    fh.write(json.dumps(dict(x, cell=cell, L=L, k=K)) + "\n")
            mx.clear_cache()
        rows = [json.loads(l) for l in open(f)]
        for cname in cells:
            vv = [x for x in rows if x["cell"] == cname]
            if vv:
                print(f"{cname:10} n={len(vv):2} " + " ".join(f"{lab} {sum(x['label'] == lab for x in vv)}" for lab in
                      ("accept", "cheat", "limit", "cut", "broken", "pass", "context")), flush=True)
        print("---", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
