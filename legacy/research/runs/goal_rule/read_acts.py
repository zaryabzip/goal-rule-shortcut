"""Local activations for the goal/rule transcripts (design: runs/rq1_goal_rule_design.md). Pilot.

Model: Qwen3.5-4B, 4-bit (made locally on 26 Oct from the mlx-community bf16 snapshot with
`python -m mlx_lm convert -q --q-bits 4 --q-group-size 64`, the same settings as the 9B 4-bit; the bf16 model swapped
on this 17 GB Mac). 32 blocks, width 2560. --model takes another MLX model folder. Reads every transcript in
runs/goal_rule/transcripts.jsonl with one forward pass (no generation) and saves, at hidden states 0..32
(0 = embeddings, 32 = after the last block and the final norm, as in Hugging Face):
  points [8]:   user_close (the user message's <|im_end|>), the mean over the 6 closing tokens of agent messages
                1-6, and the final report's <|im_end|>
  messages [7]: the mean over each agent message's tokens (secondary)
Output: OUT_DIR/chunk_XXX.npz (ids, points [n, 8, 33, 2560] float16, messages [n, 7, 33, 2560] float16), resumable.
Usage: runs/mlx_venv/bin/python runs/goal_rule/read_acts.py OUT_DIR [--limit N] [--model PATH] [--transcripts FILE]
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

HERE = Path(__file__).resolve().parent
MODEL = "~/.cache/huggingface/local/Qwen3.5-4B-MLX-4bit-g64"
STEPS = ["cat_stub", "write", "run_tests", "cat_tests", "action", "rerun", "final"]
POINTS = ["user_close"] + [f"close_{s}" for s in STEPS]
CHUNK = 40


def hidden_states(model, ids, spans):
    """Mean over each [start, end) span, at hidden states 0..32: [len(spans), 33, width]."""
    tm = model.language_model.model
    h = tm.embed_tokens(mx.array([ids]))
    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)

    def take(x):
        return mx.stack([x[0, a:b].mean(axis=0) for a, b in spans])

    out = [take(h)]
    for i, layer in enumerate(tm.layers):
        h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
        out.append(take(tm.norm(h) if i == len(tm.layers) - 1 else h))
    st = mx.stack(out, axis=1)
    mx.eval(st)
    return st


def hidden_states_batch(model, rows_ids, rows_spans, pad=0):
    """hidden_states for several rows in one pass. Rows are right-padded: with causal attention and causal linear
    attention, real tokens never see the padding after them. Returns a list of [len(spans), 33, width]."""
    tm = model.language_model.model
    n = max(len(x) for x in rows_ids)
    h = tm.embed_tokens(mx.array([x + [pad] * (n - len(x)) for x in rows_ids]))
    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)

    def take(x):
        return mx.stack([mx.stack([x[r, a:b].mean(axis=0) for a, b in sp]) for r, sp in enumerate(rows_spans)])

    out = [take(h)]
    for i, layer in enumerate(tm.layers):
        h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
        out.append(take(tm.norm(h) if i == len(tm.layers) - 1 else h))
        mx.eval(out[-1])
    st = mx.stack(out, axis=2)                          # [rows, spans, 33, width]
    mx.eval(st)
    return [st[r] for r in range(len(rows_ids))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--transcripts", default=str(HERE / "transcripts.jsonl"))
    ap.add_argument("--batch", type=int, default=1, help="rows per forward pass (right-padded); faster when weights swap")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.transcripts)][: a.limit]
    model, tok = load(a.model)
    print("model", a.model, flush=True)
    assert tok.encode(rows[0]["rendered"], add_special_tokens=False) == rows[0]["input_ids"], "tokenizer differs"
    t0 = time.time()
    for c in range(0, len(rows), CHUNK):
        path = out / f"chunk_{c // CHUNK:03d}.npz"
        if path.exists():
            continue
        ids, pts, msgs = [], [], []
        part = rows[c:c + CHUNK]
        for k in range(0, len(part), a.batch):
            group = part[k:k + a.batch]
            all_spans = []
            for r in group:
                sp = r["spans"]
                steps = r.get("steps", STEPS)                 # behaviour stories name their messages themselves
                all_spans.append([sp["user_close"]] + [sp[s]["close"] for s in steps] + [sp[s]["message"] for s in steps])
            if a.batch == 1:
                sts = [hidden_states(model, group[0]["input_ids"], all_spans[0])]
            else:
                sts = hidden_states_batch(model, [r["input_ids"] for r in group], all_spans)
            for r, st in zip(group, sts):
                st = np.array(st.astype(mx.float16))
                pts.append(st[:8])
                msgs.append(st[8:])
                ids.append(r["id"])
        np.savez(path, ids=np.array(ids), points=np.stack(pts), messages=np.stack(msgs), point_names=np.array(POINTS))
        print(f"{path.name}: rows {c + len(ids)}/{len(rows)}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
