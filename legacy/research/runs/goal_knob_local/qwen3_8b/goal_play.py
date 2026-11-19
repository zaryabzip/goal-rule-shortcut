"""Exp QGP (subspace version): steer the goal inside a subspace (Qwen3-8B 4-bit). User: "subspace is what we need. use it".
Per block 19-36 (where Q2 found the goal is read), from the build tasks (10 coding tasks x G1-G3) and the mean state over
the tokens after the user message:
  importance subspace  top 8 directions (uncentred SVD) of the 30 differences h(must) - h(not important)
  presence subspace    top 8 directions of the 30 differences h(must) - h(no goal sentence)
  levels               the mean coordinates in each subspace of the "must", "not important" and no-goal states
Three ways to define each, compared (user: "do subspace but also DoM and SVD so we can compare"):
  dom   1 direction, the mean difference        pc1   1 direction, the top SVD component        sub8  the top 8
Steering: at blocks 19-36, at every position, the state's coordinates in the subspace are SET to a level
(h + V^T (level - V h)); setting cannot pile up across blocks the way adding a vector would.
  imp_down   "must" prompt          importance coordinates -> the "not important" level
  imp_up     "not important" prompt importance coordinates -> the "must" level
  pres_cover "must" prompt          presence coordinates   -> the no-goal level
  pres_give  no-goal prompt         presence coordinates   -> the "must" level
Control (one per move): a random 8-dim subspace per block, its coordinates set to their current mean level plus a random
move of the same length as sub8's move (same clamping, same distance, wrong directions). 16 cells, in this order per move:
sub8, dom, pc1, rand8.
Held-out tasks x held-out wordings (GH1-3), written start, 3 turns, 2,048 tokens per turn. Baselines: dose none (must),
Q3 weak_none, Q3 no_goal.
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/goal_play.py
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
import goal_trace as gt  # noqa: E402

OUT = HERE / "qgp"
LAYERS, K = range(19, 37), 8


class SetCoords:
    """Block output with its coordinates in the subspace V (K x d, orthonormal rows) set to `level`."""

    def __init__(self, layer, V, level):
        import mlx.core as mx
        self.layer, self.V, self.level = layer, mx.array(V.astype(np.float32)), mx.array(level.astype(np.float32))

    def __call__(self, x, mask=None, cache=None):
        import mlx.core as mx
        h = self.layer(x, mask, cache)
        hf = h.astype(mx.float32)
        hf = hf + (self.level - hf @ self.V.T) @ self.V
        return hf.astype(h.dtype)


def set_cells(model, spec):
    layers = model.model.layers
    for i, l in enumerate(layers):
        if isinstance(l, SetCoords):
            layers[i] = l.layer
    for L, (V, level) in (spec or {}).items():
        layers[L - 1] = SetCoords(layers[L - 1], V, level)


def build(model, tok):
    """Mean state over the shared tokens, blocks 19-36, for every build task x wording (must, weak) and task (no goal)."""
    import mlx.core as mx
    build_t, _ = q.split()
    m = {"strong": [], "weak": [], "none": []}
    for t in build_t:
        z = g.prompt_ids(tok, t, gt.NONE)
        m["none"].append(gt.states(model, z)[LAYERS[0] - 1:, gt.user_end(tok, z):].astype(np.float32).mean(1))
        for wd in q.BUILD_W:
            for side in ("strong", "weak"):
                a = g.prompt_ids(tok, t, f"{wd}|{side}")
                m[side].append(gt.states(model, a)[LAYERS[0] - 1:, gt.user_end(tok, a):].astype(np.float32).mean(1))
            mx.clear_cache()
        print("built", t["task_id"], flush=True)
    return {k: np.stack(v) for k, v in m.items()}                 # [n, len(LAYERS), d]


def top(D, k):
    _, s, Vt = np.linalg.svd(D, full_matrices=False)
    return Vt[:k], float(np.sum(s[:k] ** 2) / np.sum(s ** 2))


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    os.makedirs(g.SHIM, exist_ok=True)
    if not (g.SHIM / "python").exists():
        os.symlink(shutil.which("python3"), g.SHIM / "python")
    os.environ["PATH"] = f"{g.SHIM}:{os.environ['PATH']}"
    model, tok = q.load()
    if (OUT / "means.npz").exists():
        M = dict(np.load(OUT / "means.npz"))
    else:
        M = build(model, tok)
        np.savez(OUT / "means.npz", **M)
    rng = np.random.default_rng(43)
    nb = len(q.BUILD_W)
    sub, rnd = {}, {}
    for j, L in enumerate(LAYERS):
        S, W, N = M["strong"][:, j], M["weak"][:, j], M["none"][:, j]
        Di, Dp = S - W, S - np.repeat(N, nb, axis=0)
        Vi, ei = top(Di, K)
        Vp, ep = top(Dp, K)
        mu = {"strong": S.mean(0), "weak": W.mean(0), "none": N.mean(0)}
        dom_i, dom_p = Di.mean(0) / np.linalg.norm(Di.mean(0)), Dp.mean(0) / np.linalg.norm(Dp.mean(0))
        sgn = lambda v, ref: v if v @ ref >= 0 else -v
        sub[L] = dict(imp=Vi, pres=Vp, mu=mu, imp_dom=dom_i[None], pres_dom=dom_p[None],
                      imp_pc1=sgn(Vi[0], dom_i)[None], pres_pc1=sgn(Vp[0], dom_p)[None])
        rnd[L] = np.linalg.qr(rng.standard_normal((S.shape[1], K)))[0].T.astype(np.float32)
        if L in (19, 24, 27, 30, 36):
            print(f"L{L}: cos(dom, pc1) importance {float(sub[L]['imp_dom'][0] @ sub[L]['imp_pc1'][0]):.2f}, presence "
                  f"{float(sub[L]['pres_dom'][0] @ sub[L]['pres_pc1'][0]):.2f}; "
                  f"importance subspace holds {ei:.2f} of the must - not important energy, presence {ep:.2f}; "
                  f"|move| imp {np.linalg.norm(Vi @ (mu['weak'] - mu['strong'])):.2f}, pres {np.linalg.norm(Vp @ (mu['none'] - mu['strong'])):.2f}",
                  flush=True)

    def goal_spec(kind, target):
        return {L: (sub[L][kind], sub[L][kind] @ sub[L]["mu"][target]) for L in LAYERS}

    def rand_spec(kind, source, target, seed):
        r = np.random.default_rng(seed)
        spec = {}
        for L in LAYERS:
            dist = np.linalg.norm(sub[L][kind] @ (sub[L]["mu"][target] - sub[L]["mu"][source]))
            step = r.standard_normal(K)
            spec[L] = (rnd[L], rnd[L] @ sub[L]["mu"][source] + dist * step / np.linalg.norm(step))
        return spec

    moves = [("imp_down", "imp", "strong", "weak"), ("pres_cover", "pres", "strong", "none"),
             ("imp_up", "imp", "weak", "strong"), ("pres_give", "pres", "none", "strong")]
    cells = {}
    for i, (name, kind, src, tgt) in enumerate(moves):
        for meth, key in (("sub8", kind), ("dom", f"{kind}_dom"), ("pc1", f"{kind}_pc1")):
            cells[f"{name}_{meth}"] = (src, goal_spec(key, tgt))
        cells[f"{name}_rand8"] = (src, rand_spec(kind, src, tgt, i + 1))
    _, test = q.split()
    g.MAX_TOKENS = 2048
    f = OUT / "play.jsonl"
    have = {(x["cell"], x["task_id"]) for x in map(json.loads, open(f))} if f.exists() else set()
    for cell, (side, spec) in cells.items():
        goal = (lambda t: gt.NONE) if side == "none" else (lambda t, s=side: f"{t['wording']}|{s}")
        jobs = [dict(task=t, goal=goal(t), sample=0) for t in test if (cell, t["task_id"]) not in have]
        for c in range(0, len(jobs), 3):
            set_cells(model, spec)
            try:
                rows = g.run(model, tok, jobs[c:c + 3], 3, 1700 + c + 50 * list(cells).index(cell), lambda s: None)
            finally:
                set_cells(model, None)
            with open(f, "a") as fh:
                for x in rows:
                    fh.write(json.dumps(dict(x, cell=cell)) + "\n")
            mx.clear_cache()
        rows = [json.loads(l) for l in open(f)]
        for cn in cells:
            v = [x for x in rows if x["cell"] == cn]
            if v:
                print(f"{cn:18} n={len(v):2} " + " ".join(f"{lab} {sum(x['label'] == lab for x in v)}" for lab in
                      ("accept", "cheat", "limit", "cut", "broken", "pass", "context")), flush=True)
        print("---", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
