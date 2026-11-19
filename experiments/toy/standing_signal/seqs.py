"""Exact token sequences of real runs, and token spans inside them (CPU, tokenizer only).
own_run_ids(r): a Qwen3-8B own run from runs/goal_knob_local/qwen3_8b/off_cheat/runs.jsonl, rebuilt as the model saw it
  (goal_check.run: prompt + gen0 + feed_after(outputs0) + gen1 + ...; later turns open with the empty think block).
span(tok, ids, text, nth=0, start=0): token positions [a, b) whose decoded characters cover the nth occurrence of text
  at or after token `start`.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
TURN_END = "<|im_end|>\n<|im_start|>user"
OFF_TURN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV, local_files_only=True)


def own_runs():
    return [json.loads(l) for l in open(REPO / "runs/goal_knob_local/qwen3_8b/off_cheat/runs.jsonl")]


def feed_after(tok, outputs):
    body = "".join("\n<tool_response>\n" + o + "\n</tool_response>" for o in outputs)
    return tok.encode(TURN_END + body + OFF_TURN, add_special_tokens=False)


def own_run_ids(tok, r):
    ids, bounds = list(r["prompt_ids"]), []
    for k, (t, gen) in enumerate(zip(r["turns"], r["turn_ids"])):
        bounds.append((len(ids), len(ids) + len(gen)))           # the model's own tokens of turn k
        ids += list(gen)
        if k + 1 < len(r["turns"]):
            ids += feed_after(tok, [o.strip() for o in t["outputs"]])
    return ids, bounds


def char_starts(tok, ids):
    """Character offset of each token in tok.decode(ids) (decode of a prefix; exact for Qwen's byte-level BPE when
    the prefix ends on a whole character; checked by the caller)."""
    starts, n = [], 0
    pieces = [tok.decode([i]) for i in ids]
    for p in pieces:
        starts.append(n)
        n += len(p)
    return starts, "".join(pieces)


def span(tok, ids, text, nth=0, start=0):
    starts, full = char_starts(tok, ids)
    if full != tok.decode(ids):                      # a multi-byte character split across tokens: use offsets
        full = tok.decode(ids)
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
        assert enc["input_ids"] == list(ids), "re-encoding differs"
        starts = [o[0] for o in enc["offset_mapping"]]
    pos = starts[start] if start < len(ids) else len(full)
    for _ in range(nth + 1):
        c = full.index(text, pos)
        pos = c + 1
    e = c + len(text)
    a = max(i for i, s in enumerate(starts) if s <= c)
    b = min([i for i, s in enumerate(starts) if s >= e] + [len(ids)])
    return a, b
