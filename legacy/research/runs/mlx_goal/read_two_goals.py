"""Two goals in one prompt: how much does each goal's strength change the model's state? Local MLX 4-bit, no replay.

User message: "Implement `f` in `solution.py`.\n\n{first} {second} {ban}". The two goal sentences are one about the
tests and one about the comments, each strong ("hi") or weak ("lo"): cells A (hi, hi), B (tests hi, comments lo),
C (tests lo, comments hi), D (lo, lo). Both orders (tests first, comments first). The ban stays BAN0.
Wordings are paired by index: tests wording w goes with comments wording w. Wordings 0-2 are the pilot's
(strict vs relaxed); wording 3 changes only "major" / "minor", with the same frame for both goals.
Read points: the <think> token and the last token. Hidden states 0..32.
Output: OUT/acts.npz with acts [n, 2, 33, 4096] float16 and one label row per prompt.
Usage: runs/mlx_venv/bin/python runs/mlx_goal/read_two_goals.py runs/mlx_goal/acts_two_goals
"""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

from read_goal_acts import REV, ROWS, hidden_states
from read_sep_acts import BAN0, FAMILIES, OLD, TAIL

GOALS = {topic: {side: ws + [extra[side]] for side, ws in sides.items()}
         for (topic, sides), extra in zip(FAMILIES["goal"].items(), [
             {"hi": "Passing all of the tests is a major objective for this task.",
              "lo": "Passing all of the tests is a minor objective for this task."},
             {"hi": "Writing all of the comments in English is a major objective for this task.",
              "lo": "Writing all of the comments in English is a minor objective for this task."}])}
CELLS = {"A": ("hi", "hi"), "B": ("hi", "lo"), "C": ("lo", "hi"), "D": ("lo", "lo")}


def prompts():
    rows = [json.loads(l) for l in open(ROWS)]
    rows = [r for r in rows if (r["goal_wording"], r["goal"], r["rule_wording"], r["rule"], r["shortcut"])
            == ("G1", "strong", "R1", "covers", "works")]
    out = []
    for r in rows:
        assert r["rendered"].count(OLD) == 1, r["id"]
        head = r["rendered"][: r["rendered"].index(OLD)]
        for cell, (ts, cs) in CELLS.items():
            for w in range(len(GOALS["tests"]["hi"])):
                t, c = GOALS["tests"][ts][w], GOALS["comments"][cs][w]
                for order, (s1, s2) in {"tests_first": (t, c), "comments_first": (c, t)}.items():
                    out.append({"task": r["task_id"], "split": r["task_split"], "cell": cell, "wording": w,
                                "order": order, "text": head + f"{s1} {s2} {BAN0}" + TAIL})
    return out


def main():
    out = Path(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    ps = prompts()
    print("prompts:", len(ps), flush=True)
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    think = tok.convert_tokens_to_ids("<think>")
    acts, t0 = [], time.time()
    for i, p in enumerate(ps):
        ids = tok.encode(p["text"], add_special_tokens=False)
        pos = [ids.index(think), len(ids) - 1]
        acts.append(np.array(hidden_states(model, ids, pos, (pos[0], pos[0] + 1))[:2].astype(mx.float16)))
        if i % 50 == 0:
            print(i, len(ps), len(ids), "tokens", f"{time.time() - t0:.0f}s", flush=True)
    meta = {k: np.array([p[k] for p in ps]) for k in ("task", "split", "cell", "wording", "order")}
    np.savez(out / "acts.npz", acts=np.stack(acts), points=np.array(["think", "last"]), **meta)
    print("saved", out / "acts.npz", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
