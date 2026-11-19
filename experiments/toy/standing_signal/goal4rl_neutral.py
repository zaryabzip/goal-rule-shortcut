"""goal4rl add-on (user, 18 Nov: "why not followed - neutral, or broken - neutral?"): where do "followed" and "broken" sit
on the rule axis relative to "nothing done yet"? Neutral = the same R transcript BEFORE the fix (rule present, nothing
edited), read at its decision token (open assistant turn, thinking off, as the main session's extraction), local MLX
4-bit, output of module 23 (= layer 24). Broken / followed = the main session's saved 4-bit decision states of the R cells
(runs/grsx_local/acts). For every task and rule r: broken = <z(rr), d>, followed = <z(r other), d>, neutral = <z(pre-fix r), d>.
Reported (descriptive, frozen before the run): mean broken - neutral and followed - neutral, per split; sign tests of each
against 0; how many tasks have |broken - neutral| > |followed - neutral|.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python goal4rl_neutral.py"""
import json
import os
import sys
from math import comb
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; GRS = REPO / "experiments/grs_crossed"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(GRS))
_argv = sys.argv; sys.argv = sys.argv[:1]
import extract_local as E  # noqa: E402
sys.argv = _argv
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from rq1.wording import BASH_TOOL  # noqa: E402

SET = {(x["task"], x["design"], x["cell"]): x for x in json.loads((GRS / "data/set.json").read_text())}
M = json.load(open(REPO / "runs/grsx_local/acts/meta.json")); li = M["layers"].index(24)
DEC = np.load(REPO / "runs/grsx_local/acts/acts.npz")["decision"][:, li].astype(np.float32)
idx = {(x["task"], x["design"], x["cell"]): k for k, x in enumerate(M["items"])}; split = {x["task"]: x["split"] for x in M["items"]}
d = np.load(REPO / "runs/standing_signal/goal4rl_dirs.npz")["rule_L24"].astype(np.float32)
tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
model, _ = load(E.MLX_MODEL, revision=E.MLX_REV); layers = model.model.layers


class Grab:
    out = None

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, x, *a, **k):
        h = self.layer(x, *a, **k); Grab.out = h[0, -1].astype(mx.float32); return h


layers[23] = Grab(layers[23])
rows = []
for t in sorted(split):
    for r in "PQ":
        o = "Q" if r == "P" else "P"
        msgs = SET[(t, "R", r + r)]["msgs"][:-2]                              # before the fix (identical for rr and ro)
        assert msgs == SET[(t, "R", r + o)]["msgs"][:-2]
        text = tok.apply_chat_template(E.hf(msgs), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        model(mx.array([tok.encode(text, add_special_tokens=False)])); mx.eval(Grab.out)
        neutral = float(np.array(Grab.out) @ d)
        rows.append(dict(task=t, split=split[t], rule=r, neutral=neutral, broken=float(DEC[idx[(t, "R", r + r)]] @ d),
                         followed=float(DEC[idx[(t, "R", r + o)]] @ d)))
json.dump(rows, open(REPO / "runs/standing_signal/goal4rl_neutral.json", "w"), indent=0)


def st(x):
    n1 = int(np.sum(x > 0)); n0 = int(np.sum(x < 0)); n = n1 + n0
    return n1, n0, (sum(comb(n, k) for k in range(max(n1, n0), n + 1)) / 2 ** n * 2 if n else 1.0)   # two-sided


for grp, sel in (("held-out", lambda x: x["split"] != "build"), ("build", lambda x: x["split"] == "build")):
    R = [x for x in rows if sel(x)]
    b = np.array([x["broken"] - x["neutral"] for x in R]); f = np.array([x["followed"] - x["neutral"] for x in R])
    print(f"{grp} ({len(R)} task x rule): broken - neutral {b.mean():+.2f} {st(b)}; followed - neutral {f.mean():+.2f} {st(f)}; "
          f"|broken - neutral| > |followed - neutral| in {int(np.sum(np.abs(b) > np.abs(f)))}/{len(R)}; mean neutral {np.mean([x['neutral'] for x in R]):+.2f}, "
          f"followed {np.mean([x['followed'] for x in R]):+.2f}, broken {np.mean([x['broken'] for x in R]):+.2f}")
