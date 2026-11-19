"""The model's own first tokens after each goal / rule sentence given alone as the user message. Greedy, thinking on.
Usage: runs/mlx_venv/bin/python runs/goal_rule/next_tokens.py MODEL [REVISION] > OUT.txt
"""
import sys
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_transcripts import GOALS, RULES    # noqa: E402

N = 40
model, tok = load(sys.argv[1], revision=sys.argv[2] if len(sys.argv) > 2 else None)
greedy = make_sampler(temp=0.0)
print("model", sys.argv[1], "greedy, thinking on, first", N, "tokens (first 10 marked with |)")
for k, s in {**GOALS, **RULES}.items():
    p = tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=True)
    out = generate(model, tok, p, max_tokens=N, sampler=greedy, verbose=False)
    ids = tok.encode(out, add_special_tokens=False)
    print(f"\n{k} {s}\n  {tok.decode(ids[:10])!r} | {tok.decode(ids[10:])!r}")
