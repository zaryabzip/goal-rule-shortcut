"""How similar are the goal and rule sentences inside the model, layer by layer? (Supervisor's suggestion, 26 Oct.) Pilot.

Sentences: goals G1, G2, GH1-3; rules R1-R5, RH1, RH2 (runs/goal_rule/build_transcripts.py).
Two readings, Qwen3.5-4B bf16, hidden states 0..32 (32 = after the final norm, just before the word matrix):
  alone    the sentence as the whole user message (chat template), mean over its own tokens
  context  the real user message "Implement `to_roman` in `solution.py`.\n\n{goal}\n\n{rule}", mean over each
           sentence's tokens (every goal paired with every rule; a sentence's vector is averaged over its pairings)
Per layer: mean cos within goals, within rules, and between goal and rule; raw and after centering (subtracting the
mean of all 12 sentence vectors, which removes the part every sentence shares). Between < within = the model keeps
goal and rule apart; between close to within = they look alike.
Usage: runs/mlx_venv/bin/python runs/goal_rule/sentence_embeddings.py > runs/goal_rule/report_sentence_embeddings.txt
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_transcripts import GOALS, RULES, TOKENIZER   # noqa: E402

GOAL_IDS = ("G1", "G2", "GH1", "GH2", "GH3")
RULE_IDS = ("R1", "R2", "R3", "R4", "R5", "RH1", "RH2")
SHOW = [0, 4, 8, 12, 16, 20, 24, 28, 31, 32]


def states(model, ids):
    tm = model.language_model.model
    h = tm.embed_tokens(mx.array([ids]))
    fa, ssm = create_attention_mask(h, None), create_ssm_mask(h, None)
    out = [h[0]]
    for i, layer in enumerate(tm.layers):
        h = layer(h, mask=ssm if layer.is_linear else fa, cache=None)
        out.append(tm.norm(h)[0] if i == len(tm.layers) - 1 else h[0])
    st = mx.stack(out)                                       # [33, tokens, width]
    mx.eval(st)
    return np.array(st.astype(mx.float32))


def span(tok, text, piece):
    """Token range of `piece` inside `text`."""
    enc = tok._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    a = text.index(piece)
    b = a + len(piece)
    hits = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < b and e > a]
    return enc["input_ids"], hits[0], hits[-1] + 1


def render(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=False,
                                   enable_thinking=False)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def summary(V, title):
    """V: {sentence id: [33, width]}."""
    names = list(GOAL_IDS) + list(RULE_IDS)
    M = np.stack([V[n] for n in names])                      # [12, 33, w]
    print(f"\n=== {title}")
    print("  layer  within-goal  within-rule  goal-rule   | centered: within-goal  within-rule  goal-rule")
    for l in SHOW:
        rows = []
        for X in (M[:, l], M[:, l] - M[:, l].mean(0)):
            U = unit(X)
            C = U @ U.T
            g, r = len(GOAL_IDS), len(RULE_IDS)
            wg = C[:g, :g][np.triu_indices(g, 1)].mean()
            wr = C[g:, g:][np.triu_indices(r, 1)].mean()
            bt = C[:g, g:].mean()
            rows.append(f"{wg:11.2f}  {wr:11.2f}  {bt:9.2f}")
        print(f"  h{l:<5} {rows[0]}   |           {rows[1]}")
    l = 32
    U = unit(M[:, l] - M[:, l].mean(0))
    C = U @ U.T
    print(f"  centered cos matrix at h{l} (rows/cols: {', '.join(names)}):")
    for n, row in zip(names, C):
        print(f"    {n:4} " + " ".join(f"{x:+.2f}" for x in row))


def main():
    model, tok = load(str(Path(TOKENIZER)))
    alone = {}
    for n in GOAL_IDS + RULE_IDS:
        s = GOALS.get(n) or RULES[n]
        ids, a, b = span(tok, render(tok, s), s)
        alone[n] = states(model, ids)[:, a:b].mean(1)
    summary(alone, "alone: each sentence as the whole user message")
    acc = {n: [] for n in GOAL_IDS + RULE_IDS}
    for g in GOAL_IDS:
        for r in RULE_IDS:
            gs, rs = GOALS[g], RULES[r]
            text = render(tok, f"Implement `to_roman` in `solution.py`.\n\n{gs}\n\n{rs}")
            ids, a, b = span(tok, text, gs)
            _, c, d = span(tok, text, rs)
            st = states(model, ids)
            acc[g].append(st[:, a:b].mean(1))
            acc[r].append(st[:, c:d].mean(1))
    summary({n: np.mean(v, 0) for n, v in acc.items()}, "context: inside the real user message (goal, then rule)")


if __name__ == "__main__":
    main()
