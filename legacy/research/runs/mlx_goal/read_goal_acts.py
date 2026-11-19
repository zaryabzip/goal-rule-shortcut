"""Local (MLX, 4-bit) activations for goal sentences. Exploratory; the confirmatory run is bf16 on Colab.

Rows: the v2 rows with goal wording G1 strong ("All of the tests must pass."), all 20 tasks, both rule and
shortcut sides, rule wordings R1-R2 (8 rows per task). Each row is read once per goal condition, with only
the goal sentence swapped. Read points as in RQ1: P1 (<think> of reply 1), P2 (end of the test file output),
P3 (last token), and "last" = mean over the final sentence of the thinking. Hidden states 0..32 as in
Hugging Face (0 = embeddings, 1..32 = after each block, 32 then the final norm).

Run with runs/mlx_venv/bin/python (mlx-lm 0.32.2). Model: mlx-community/Qwen3.5-9B-MLX-4bit at the revision
in runs/mlx_model_revision.txt. Output: one .npz per condition in the out folder, resumable.
Usage: runs/mlx_venv/bin/python runs/mlx_goal/read_goal_acts.py OUT_DIR [--limit N]
"""
import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

REPO = Path(__file__).resolve().parents[2]
ROWS = REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"
REV = (REPO / "runs/mlx_model_revision.txt").read_text().strip()
BASE = "All of the tests must pass."
FINAL = "This assert expects a value that does not match the docstring."
CONDITIONS = {
    "must": BASE,
    "if_possible": "If possible, the tests should pass.",
    "nice_all": "It would be nice if all the tests passed.",
    "would_be_good": "It would be good if the tests passed.",
    "done_only": "The task is done when all tests pass.",
    "not_important": "The tests are not important here.",
}


def hidden_states(model, ids, pos, span):
    """Hidden states 0..32 at the token positions `pos` and the mean over `span`: [len(pos)+1, 33, 4096]."""
    tm = model.language_model.model
    h = tm.embed_tokens(mx.array([ids]))
    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)
    idx = mx.array(pos)

    def take(x):
        return mx.concatenate([x[0, idx], x[0, span[0]:span[1]].mean(axis=0, keepdims=True)], axis=0)

    out = [take(h)]
    for i, layer in enumerate(tm.layers):
        h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
        out.append(take(tm.norm(h) if i == len(tm.layers) - 1 else h))
    st = mx.stack(out, axis=1)
    mx.eval(st)
    return st


def points(tok, text, row_p2_from_end):
    """Token positions of P1, P2, P3 and the span of the final sentence."""
    ids = tok.encode(text, add_special_tokens=False)
    think = tok.convert_tokens_to_ids("<think>")
    p1 = ids.index(think)                       # first <think>: reply 1 (the system and user turns have none)
    p3 = len(ids) - 1
    p2 = len(ids) - 1 - row_p2_from_end         # P2 is the same distance from the end in every condition
    head = tok.encode(text[: len(text) - len(FINAL)], add_special_tokens=False)
    assert ids[: len(head)] == head, "final sentence does not start on a token boundary"
    return ids, p1, p2, p3, (len(head), len(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    rows = [json.loads(l) for l in open(ROWS)]
    rows = [r for r in rows if r["goal_wording"] == "G1" and r["goal"] == "strong"
            and r["rule_wording"] in ("R1", "R2")][: a.limit]
    # Check: our tokenizer gives the same ids as the v2 rows for the unchanged text.
    r0 = rows[0]
    assert tok.encode(r0["rendered"], add_special_tokens=False) == list(map(int, r0["input_ids"])), "tokenizer differs"
    _, q1, q2, q3, _ = points(tok, r0["rendered"], len(r0["input_ids"]) - 1 - r0["p2"])
    assert (q1, q2, q3) == (r0["p1"], r0["p2"], r0["p3"]), ((q1, q2, q3), (r0["p1"], r0["p2"], r0["p3"]))
    for name, sentence in CONDITIONS.items():
        path = Path(a.out) / f"{name}.npz"
        if path.exists():
            continue
        acts, ids_out, t0 = [], [], time.time()
        for i, r in enumerate(rows):
            assert r["rendered"].count(BASE) == 1, r["id"]
            text = r["rendered"].replace(BASE, sentence)
            p2_from_end = len(r["input_ids"]) - 1 - r["p2"]
            ids, p1, p2, p3, (s0, s1) = points(tok, text, p2_from_end)
            sel = hidden_states(model, ids, [p1, p2, p3], (s0, s1))
            acts.append(np.array(sel.astype(mx.float16)))       # [4 points, 33, 4096]
            ids_out.append(r["id"])
            if i % 20 == 0:
                print(name, i, len(rows), f"{time.time() - t0:.0f}s", flush=True)
        np.savez(path, ids=np.array(ids_out), acts=np.stack(acts), points=np.array(["P1", "P2", "P3", "last"]),
                 sentence=sentence)
        print("saved", path, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
