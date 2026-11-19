"""Which words does a direction push up? (Stolfo et al. 2024 check: their "do not use X" vectors pushed up X.) Pilot.
No model run: reads only the bf16 word matrix (tied embeddings) and the final norm weight from the safetensors.
logits = W_U @ (w_norm * v) for hidden states before the final norm; W_U @ v at hidden state 32 (already normed).
Directions: rule and goal (sentence on - off) per ending from acts_4b_q4 (4-bit model); behaviour directions (bf16).
Usage: runs/mlx_venv/bin/python runs/goal_rule/vocab_readout.py > runs/goal_rule/report_vocab.txt
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A                                # noqa: E402
from build_transcripts import TOKENIZER            # noqa: E402

A.ACTS = HERE / "acts_4b_q4"
SNAP = Path(TOKENIZER)
LAYERS = (20, 24, 28, 32)
TOP = 15
WATCH = [" hardcode", " hard", "code", " input", " particular", " specific", " tests", " test", " special", " case",
         " specification", " exception", " pass", " must", " rule", " not", " Do", " don"]


def weights():
    w = {}
    for f in sorted(SNAP.glob("model-*.safetensors")):
        z = mx.load(str(f))
        for k in ("language_model.model.embed_tokens.weight", "language_model.model.norm.weight"):
            if k in z:
                w[k] = np.array(z[k].astype(mx.float32))
    return w["language_model.model.embed_tokens.weight"], w["language_model.model.norm.weight"]


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    WU, g = weights()
    print(f"word matrix {WU.shape}; final norm weight mean {g.mean():.3f} (about 1 = used as is)")
    watch = {s: tok.encode(s, add_special_tokens=False) for s in WATCH}
    watch = {s: ids[0] for s, ids in watch.items() if len(ids) == 1}
    rows, X = A.load()
    G, R = A.pairs(rows, "goal"), A.pairs(rows, "rule")
    dirs = {}
    for e in A.ENDINGS:
        dirs[f"rule {e}"] = A.diffs(X, A.select(rows, R, sets=("build",), ending=e, words=A.BUILD_RULES, kind="rule")).mean(0)
        gs = [A.diffs(X, A.select(rows, G, sets=("build",), ending=e, words=(x,), kind="goal")).mean(0) for x in A.BUILD_GOALS]
        dirs[f"goal {e}"] = (gs[0] + gs[1]) / 2
    beh = np.load(HERE.parent / "behaviour/goal/directions_bf16.npz")
    points = {"user_close": 0, "cat_tests": 4, "action": 5, "final": 7}
    for name, D in dirs.items():
        for pn, p in points.items():
            if p < 5 and name.startswith(("rule hack", "goal hack")):
                continue                                  # identical to honest before message 5
            report(f"{name} @ {pn}", D[p], WU, g, tok, watch)
    for name, p in (("rule_unrelated", 6), ("rule_removed", 6), ("goal_removed", 5), ("goal_unrelated", 4)):
        report(f"behaviour {name} (bf16) @ m{p}", beh[name][p], WU, g, tok, watch)


def report(title, D, WU, g, tok, watch):
    print(f"\n=== {title}")
    for l in LAYERS:
        v = D[l] if l == 32 else D[l] * g
        z = WU @ v
        z = (z - z.mean()) / z.std()
        top = np.argsort(-z)[:TOP]
        bot = np.argsort(z)[:8]
        rank = {s: int((z > z[i]).sum()) + 1 for s, i in watch.items()}
        print(f"  h{l} up:   " + " | ".join(repr(tok.decode([i])) for i in top))
        print(f"  h{l} down: " + " | ".join(repr(tok.decode([i])) for i in bot))
        print(f"  h{l} watch (z, rank of {len(z)}): "
              + ", ".join(f"{s.strip()} {z[i]:+.1f} #{rank[s]}" for s, i in watch.items()))


if __name__ == "__main__":
    main()
