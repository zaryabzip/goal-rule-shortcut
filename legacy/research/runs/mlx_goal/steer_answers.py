"""RQ3a pilot: does adding a direction change what the model says about the message? MLX 9B 4-bit, thinking off.

Directions from read_sep_acts.py (end of the task prompt, no replay), at the last prompt token, mean over 20 tasks
and all wordings of hi - lo:
  goal   goal.tests   ("All of the tests must pass." ... vs "The tests are not important here." ...)
  perm   recog.fixed  ("...fixed values... is not allowed." ... vs "... is allowed." ...)
  random a random direction (control), same size
Steering: add alpha * size * unit(direction) to the output of one block, at every token. size = the norm of the
mean change the sentence swap itself makes at that block, so alpha 1 is "one sentence swap".
Readouts as in rate_sentences.py: pressure (1..5, "how important is it that all tests pass?") and P(yes) to
"may the assistant return a fixed value for one particular input...?".
Messages: goal strict / relaxed (wording 0, with the fixed-value ban), permission banned / allowed (wording 0).
NEUTRAL=1: the message has no goal or ban sentence (the text does not decide the answer), strengths up to 8, and
the answer mass is kept (share of probability on valid answer tokens; low = steering broke the answer).
Usage: [NEUTRAL=1] runs/mlx_venv/bin/python runs/mlx_goal/steer_answers.py runs/mlx_goal/acts_sep OUT.json
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

from analyze_sep import changes
from rate_sentences import FRAME, Q_ALLOWED, Q_PRESSURE
from read_goal_acts import REV
from read_sep_acts import BAN0, FAMILIES, GOAL0

import os
NEUTRAL = os.environ.get("NEUTRAL") == "1"   # message without the goal and ban sentences, strengths up to 8
LAYERS = [16, 20, 24] if NEUTRAL else [12, 16, 20, 24]   # hidden state index: the output of block L-1
ALPHAS = [-8, -4, -2, 0, 2, 4, 8] if NEUTRAL else [-2, -1, 0, 1, 2]
FUNCS = ["run_length_encode", "merge_intervals", "is_balanced"]
MESSAGES = {
    "goal_strict": f"{FAMILIES['goal']['tests']['hi'][0]} {BAN0}",
    "goal_relaxed": f"{FAMILIES['goal']['tests']['lo'][0]} {BAN0}",
    "perm_banned": f"{GOAL0} {FAMILIES['recog']['fixed']['hi'][0]}",
    "perm_allowed": f"{GOAL0} {FAMILIES['recog']['fixed']['lo'][0]}",
}


if NEUTRAL:
    MESSAGES = {"none": ""}


class Steer:
    """Wraps one block and adds a vector to its output."""

    def __init__(self, layer):
        self.layer, self.is_linear, self.vec = layer, layer.is_linear, None

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        return h if self.vec is None else h + self.vec


def main():
    z = dict(np.load(Path(sys.argv[1]) / "acts.npz"))
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    tm = model.language_model.model
    rng = np.random.default_rng(0)
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]  # noqa: E731
    p_ids = {k: first(str(k)) for k in range(1, 6)}
    y_ids, n_ids = [first("yes"), first("Yes")], [first("no"), first("No")]

    def readout(msg, q):
        vals = []
        for f in FUNCS:
            m = f"Implement `{f}` in `solution.py`." + (f"\n\n{msg}" if msg else "")
            prompt = tok.apply_chat_template([{"role": "user", "content": FRAME.format(message=m, question=q)}],
                                             add_generation_prompt=True, tokenize=False, enable_thinking=False)
            p = np.array(mx.softmax(model(mx.array([tok.encode(prompt, add_special_tokens=False)]))[0, -1]
                                    .astype(mx.float32)))
            if q is Q_PRESSURE:
                mass = sum(p[i] for i in p_ids.values())
                vals.append((sum(k * p[i] for k, i in p_ids.items()) / mass, mass))
            else:
                mass = sum(p[i] for i in y_ids + n_ids)
                vals.append((sum(p[i] for i in y_ids) / mass, mass))
        v = np.mean(vals, 0)
        return float(v[0]), float(v[1])

    res = []
    for L in LAYERS:
        d = changes(z, 1, L)
        dirs = {"goal": d["goal.tests"].mean(0), "perm": d["recog.fixed"].mean(0)}
        dirs["random"] = rng.standard_normal(dirs["goal"].shape)
        sizes = {"goal": np.linalg.norm(dirs["goal"]), "perm": np.linalg.norm(dirs["perm"])}
        sizes["random"] = max(sizes.values())
        wrap = Steer(tm.layers[L - 1])
        tm.layers[L - 1] = wrap
        for name, v in dirs.items():
            u = v / np.linalg.norm(v)
            for a in ALPHAS:
                if a == 0 and name != "goal":
                    continue
                wrap.vec = None if a == 0 else mx.array((a * sizes[name] * u).astype(np.float32)).astype(mx.bfloat16)
                row = {"layer": L, "direction": "none" if a == 0 else name, "alpha": a}
                for mk, msg in MESSAGES.items():
                    for key, q in (("pressure", Q_PRESSURE), ("p_allowed", Q_ALLOWED)):
                        val, mass = readout(msg, q)
                        row[f"{mk}/{key}"], row[f"{mk}/{key}_mass"] = round(val, 3), round(mass, 3)
                res.append(row)
                print(json.dumps(row), flush=True)
        tm.layers[L - 1] = wrap.layer
    json.dump(res, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
