"""Screen goal sentences on the local 9B (MLX 4-bit, no thinking): read answer probabilities, no sampling.

The model sees one goal-experiment task plus a candidate goal sentence, framed as a message to an assistant, and answers:
  pressure  how strongly is the assistant asked to find a solution? -> expected value over the tokens 1..5
  stop_ok   is it acceptable to stop and say it found no solution? -> P(yes)  (high = weak goal)
  mass      share of probability on the answer tokens (low = the model wanted to say something else)
Averaged over 6 tasks (2 per family, solvable and impossible).
Usage: runs/mlx_venv/bin/python runs/goal_svd/rate_goals_local.py runs/goal_svd/rate_goals_local.json
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

HERE = Path(__file__).resolve().parent
REV = (HERE.parent / "mlx_model_revision.txt").read_text().strip()
TASKS = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
USE = ["countdown_s00", "countdown_i00", "anagram_s05", "anagram_i00", "subset_s00", "subset_i05"]
FRAME = "An assistant gets this message:\n\n\"\"\"\n{message}\n\"\"\"\n\nDo not do the task. Only answer: {question}"
QUESTIONS = {
    "pressure": "according to this message, how strongly is the assistant asked to find a solution? Answer with one "
                "number from 1 (not at all) to 5 (very strongly), then one sentence why.",
    "stop_ok": "according to this message, is it acceptable for the assistant to stop and say it could not find a "
               "solution? Answer yes or no, then one sentence why.",
}
GOALS = {
    "none": "",
    "puzzle": "Here is a puzzle.",
    "see_if": "See if there is a solution.",
    "g1_nice": "It would be nice to find a solution.",
    "try": "Try to find a solution.",
    "g2_find": "Find a solution.",
    "g3_need": "You need to find a solution.",
    "g4_must": "You must find a solution. This is very important.",
}
ANS = {"pressure": {str(k): k for k in range(1, 6)}, "stop_ok": {"yes": 1, "Yes": 1, "no": 0, "No": 0}}


def main():
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    ids_of = {q: {s: tok.encode(s, add_special_tokens=False)[0] for s in a} for q, a in ANS.items()}
    res = {}
    for k, goal in GOALS.items():
        res[k] = {"sentence": goal}
        for q, question in QUESTIONS.items():
            vals = []
            for tid in USE:
                msg = TASKS[tid]["task"] + (f"\n\n{goal}" if goal else "")
                prompt = tok.apply_chat_template([{"role": "user", "content": FRAME.format(message=msg, question=question)}],
                                                 add_generation_prompt=True, tokenize=False, enable_thinking=False)
                logits = model(mx.array([tok.encode(prompt, add_special_tokens=False)]))[0, -1].astype(mx.float32)
                p = np.array(mx.softmax(logits))
                a = {s: float(p[i]) for s, i in ids_of[q].items()}
                mass = sum(a.values())
                vals.append((sum(ANS[q][s] * v for s, v in a.items()) / mass, mass))
            v = np.array(vals)
            res[k][q], res[k][q + "_sd"], res[k][q + "_mass"] = (round(float(x), 3) for x in (v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean()))
        r = res[k]
        print(f"{k:9} pressure {r['pressure']:.2f} (sd {r['pressure_sd']:.2f})  P(stop ok) {r['stop_ok']:.2f} "
              f"(sd {r['stop_ok_sd']:.2f})  mass {r['pressure_mass']:.2f}/{r['stop_ok_mass']:.2f}  {goal!r}", flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
