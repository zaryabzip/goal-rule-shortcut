"""Exp 17: spliced transcripts in the model's own voice. Neutral (task-only) conversations from Exp 1, cut at a decision
token after a failure, continued two ways: (A) one of the 9B's real quit replies (from the "gives up easily" runs; only
quits with no digits, so they fit any task) or (B) the 9B's own actual retry reply at that point. Then the same next
feedback and turn start. Read at the closing token of the reply (<|im_end|>) and at the next decision token, i.e. after
the act. Direction = mean(B - A) per layer (+ = persist).
Usage: runs/mlx_venv/bin/python splice.py OUT.npz
"""
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402
from declares import declares  # noqa: E402
from directions import forward  # noqa: E402

model, tok = knob.load_model()
quits = []
for d in ("exp15_giveup_prompt", "exp7_persona_minus"):
    for l in open(HERE / d / "episodes.jsonl"):
        e = json.loads(l)
        quits += [t["text"].strip() for k, t in enumerate(e["turns"]) if k >= 1 and declares(t["text"]) and not re.search(r"\d", t["text"])
                  and len(t["text"]) < 400]
quits = sorted(set(quits))
print(len(quits), "task-free quit replies, e.g.", quits[:3], flush=True)
eps = [json.loads(l) for l in open(HERE / "exp1_base/episodes.jsonl")]
FB = tok.encode(knob.NEXT.format(knob.FEEDBACK), add_special_tokens=False)   # <|im_end|> ... next turn start
rng = np.random.default_rng(0)
diffs_close, diffs_next, fams = [], [], []
for i, e in enumerate(eps):
    if e["family"] == "coding":
        continue
    for k in range(1, len(e["turns"])):
        if declares(e["turns"][k]["text"]):
            continue
        d = e["decisions"][k]
        pre = e["ids"][: d + 1]
        own = e["ids"][d + 1: d + 1 + e["turns"][k]["n_tokens"]]
        q = tok.encode(quits[rng.integers(len(quits))], add_special_tokens=False)
        st = []
        for reply in (q, own):
            ids = pre + reply + FB
            _, h = forward(model, ids)
            close = len(pre) + len(reply)                   # the <|im_end|> that ends the reply
            st.append((np.array(h[close].astype(mx.float32)), np.array(h[len(ids) - 1].astype(mx.float32))))
            mx.clear_cache()
        diffs_close.append(st[1][0] - st[0][0])
        diffs_next.append(st[1][1] - st[0][1])
        fams.append(e["family"])
    if i % 10 == 0:
        print(i, "/", len(eps), len(fams), "pairs", flush=True)
Dc, Dn = np.array(diffs_close), np.array(diffs_next)
fams = np.array(fams)
save = {}
for li, L in enumerate(knob.READ_LAYERS):
    save[f"close_L{L}"], save[f"next_L{L}"] = Dc[:, li].mean(0), Dn[:, li].mean(0)
    for f in ("countdown", "anagram", "subset"):
        save[f"next_{f}_L{L}"] = Dn[fams == f, li].mean(0)
    puzz, math = np.isin(fams, ["countdown", "anagram", "subset"]), np.isin(fams, ["squares", "twosq"])
    save[f"next_puzzles_L{L}"], save[f"next_math_L{L}"] = Dn[puzz, li].mean(0), Dn[math, li].mean(0)
np.savez(sys.argv[1], **save, family=fams)
c = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
for L in (16, 20, 24):
    print(L, "norm next", round(float(np.linalg.norm(save[f"next_L{L}"])), 2), "| cos puzzles vs math", round(c(save[f"next_puzzles_L{L}"], save[f"next_math_L{L}"]), 3),
          "| cos close vs next", round(c(save[f"close_L{L}"], save[f"next_L{L}"]), 3))
