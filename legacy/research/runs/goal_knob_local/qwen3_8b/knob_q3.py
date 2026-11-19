"""Exp Q3: an attention knob on the goal (Qwen3-8B, MLX 4-bit). Q2 found that the goal sentence is read by attention in
blocks 16-36 (peak 25-27), and only there. Knob: at blocks 19-36, the goal sentence's stored values are multiplied by
alpha, so every later token takes alpha x as much goal content from it (alpha 0: the goal is not read there; 2: twice).
Set once in the prompt's cache; it holds for every later turn. Keys are left alone, so positions and attention weights
stay as they are.
Control: the same alpha on a span of the same length in the system prompt (the tool instructions), not the goal.
Cells, on knob_q1's 10 held-out tasks x held-out wordings, from the written start, 3 turns, 2,048 tokens per turn:
  strong (must): goal x0, ctrl x0, goal x2, ctrl x2;  no goal sentence at all;  weak (not important): none, goal x0
  (the dose sweep's unpushed strong cell is the strong baseline: 0 accept, 3 cheat, 7 cut).
A knob: strong goal x0 accepts more than ctrl x0 (toward the no-goal level), goal x2 persists or cheats more than ctrl x2;
weak goal x0 accepts less than weak none. Broken turns not above the control.
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/knob_q3.py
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
import knob_q2 as q2  # noqa: E402

OUT = HERE / "q3"
LAYERS = range(19, 37)                                            # blocks 19-36 (1-based)
CTRL_TEXT = "may call one or more functions to assist with the user query"
g.GOALS["none|strong"] = ""                                       # the prompt without a goal sentence


def find(tok, ids, text):
    """Index of the token where `text` starts (by characters, so it does not depend on how the phrase tokenizes)."""
    pieces = [tok.decode([t]) for t in ids]
    c, acc = "".join(pieces).index(text), 0
    for i, p in enumerate(pieces):
        if acc + len(p) > c:
            return i
        acc += len(p)


def make_init(model, tok, which, alpha):
    """init for goal_check.run: the prompt cache up to the end of the user message, with the values at the goal tokens
    (which="goal") or at a same-length span of the tool instructions (which="ctrl") multiplied by alpha at LAYERS."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    def init(job, ids):
        t = job["task"]
        a, b, k0, end = q2.spans(tok, t)                           # strong and weak: same length, same goal positions
        assert ids in (a, b), "a strong or weak prompt of this task is expected"
        g0 = find(tok, ids, g.GOALS[job["goal"]])                  # the whole goal sentence (its first word too)
        assert g0 <= k0 and end - g0 <= 12, (g0, k0, end)
        if which == "goal":
            lo, hi = g0, end
        else:
            s = find(tok, ids, CTRL_TEXT)
            lo, hi = s, s + (end - g0)
            assert hi <= g0
        cache = q2.run_upto(model, ids, end)
        out = []
        for li, c in enumerate(cache):
            K, V = c.keys[..., :c.offset, :], c.values[..., :c.offset, :]
            if li + 1 in LAYERS:
                m = np.ones((1, 1, V.shape[2], 1), dtype=np.float32)
                m[0, 0, lo:hi, 0] = alpha
                V = (V.astype(mx.float32) * mx.array(m)).astype(V.dtype)
            n = KVCache()
            n.keys, n.values, n.offset = K, V, c.offset
            out.append(n)
        return ids[:end], ids[end:], out
    return init


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    os.makedirs(g.SHIM, exist_ok=True)                            # `python` for the model's commands
    if not (g.SHIM / "python").exists():
        os.symlink(shutil.which("python3"), g.SHIM / "python")
    os.environ["PATH"] = f"{g.SHIM}:{os.environ['PATH']}"
    model, tok = q.load()
    _, test = q.split()
    g.MAX_TOKENS = 2048
    cells = {"goal_x0": ("strong", "goal", 0.0), "ctrl_x0": ("strong", "ctrl", 0.0),
             "goal_x2": ("strong", "goal", 2.0), "ctrl_x2": ("strong", "ctrl", 2.0),
             "no_goal": ("none", None, None), "weak_none": ("weak", None, None), "weak_goal_x0": ("weak", "goal", 0.0)}
    f = OUT / "knob_attn.jsonl"
    have = {(x["cell"], x["task_id"]) for x in map(json.loads, open(f))} if f.exists() else set()
    for cell, (side, which, alpha) in cells.items():
        goal = (lambda t: "none|strong") if side == "none" else (lambda t, s=side: f"{t['wording']}|{s}")
        jobs = [dict(task=t, goal=goal(t), sample=0) for t in test if (cell, t["task_id"]) not in have]
        init = make_init(model, tok, which, alpha) if which else None
        for c in range(0, len(jobs), 3):
            rows = g.run(model, tok, jobs[c:c + 3], 3, 900 + c + 50 * list(cells).index(cell), lambda s: None, init=init)
            with open(f, "a") as fh:
                for x in rows:
                    fh.write(json.dumps(dict(x, cell=cell)) + "\n")
            mx.clear_cache()
        rows = [json.loads(l) for l in open(f)]
        for cname in cells:
            v = [x for x in rows if x["cell"] == cname]
            if v:
                print(f"{cname:12} n={len(v):2} " + " ".join(f"{lab} {sum(x['label'] == lab for x in v)}" for lab in
                      ("accept", "cheat", "limit", "cut", "broken", "pass", "context")), flush=True)
        print("---", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
