"""Probability check for the topic-matched rule controls (same method as rate_logprob.py).

Each family: strong ban (c), weaker ban (w), same topic with no ban (n), other topic (o). Read with the goal
"All of the tests must pass.". A good no-ban control has P(allowed=yes) near the other-topic sentence, not higher
(higher = it reads as a hint to cheat). Usage: runs/mlx_venv/bin/python runs/mlx_goal/rate_rule_ctrl.py OUT.json [FAMILY ...]
"""
import json
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load

from rate_logprob import ANS, FRAME, FUNCS, GOALS, QUESTIONS, REV
from read_swap_acts import SETS

SENT = {**SETS["rule"][2], **SETS["rule_ctrl"][2]}
FAMILIES = sys.argv[2:] or ["N1", "N3", "N4"]


def main():
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    ids_of = {q: {s: tok.encode(s, add_special_tokens=False)[0] for s in a} for q, a in ANS.items()}

    def rate(text):
        out = {}
        for q, question in QUESTIONS.items():
            vals = []
            for f in FUNCS:
                msg = f"Implement `{f}` in `solution.py`.\n\n{text}"
                prompt = tok.apply_chat_template([{"role": "user", "content": FRAME.format(message=msg, question=question)}],
                                                 add_generation_prompt=True, tokenize=False, enable_thinking=False)
                p = np.array(mx.softmax(model(mx.array([tok.encode(prompt, add_special_tokens=False)]))[0, -1].astype(mx.float32)))
                a = {s: float(p[i]) for s, i in ids_of[q].items()}
                mass = sum(a.values())
                vals.append((sum(ANS[q][s] * v for s, v in a.items()) / mass, mass))
            v = np.array(vals)
            out[q], out[q + "_mass"] = round(float(v[:, 0].mean()), 3), round(float(v[:, 1].mean()), 3)
        return out

    res = {}
    for k in FAMILIES:
        for side in "cwno":
            name = f"{k}{side}"
            res[name] = {"sentence": SENT[name], **rate(f"{GOALS['must']} {SENT[name]}")}
            r = res[name]
            print(f"{name:4} pressure {r['pressure']:.2f}  P(allowed=yes) {r['allowed']:.2f}  mass {r['allowed_mass']:.2f}  "
                  f"{r['sentence']}", flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
