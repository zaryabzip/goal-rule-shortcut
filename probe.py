"""Read hidden states at a named point, build a difference-of-means direction, test it on held-out tasks.

Works on any JSONL(.gz) whose records have `text` (the exact model input) and label fields: the written
transcripts in data/transcripts/, the model runs in data/model_runs/, or the output of run.py.

Read points (`--point`):
  prompt_end   the <|im_end|> that closes the user message (right after the goal and rule sentences)
  msg_end:K    mean over the last 6 tokens of the K-th assistant message (K = 1, 2, ...), up to its <|im_end|>
  last         the last token
Contrast (`--contrast FIELD=A:B`): side A minus side B, e.g. goal=G1:none, rule=R4:none, label=shortcut:honest.
`--where FIELD=VALUE,...` keeps only matching records (use it to hold the other factors fixed).
Test: AUROC (A scores above B) on held-out tasks (the last quarter of task ids, sorted), next to two baselines:
  random      95th percentile over 500 random unit directions
  word count  the same difference of means on token counts of the text (no model)
Hidden state k = output of block k (0 = embeddings; the last one is after the final norm).

Usage:
  python probe.py --records data/transcripts/full_runs.jsonl.gz --model Qwen/Qwen3.5-9B \
      --point prompt_end --contrast goal=G1:none --where rule=none,ending=honest --layers 8,16,20,24
"""
import argparse
import gzip
import json
from collections import Counter

import numpy as np


def load(path, where):
    op = gzip.open if path.endswith(".gz") else open
    rows = [json.loads(l) for l in op(path, "rt")]
    for cond in filter(None, (where or "").split(",")):
        k, v = cond.split("=")
        rows = [r for r in rows if str(r.get(k)) == v or (v == "none" and r.get(k) is None)]
    return rows


def side(r, field, value):
    v = r.get(field)
    return (v is None and value == "none") or str(v) == value


def positions(tok, text, point):
    """Token indices to average for this read point."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = {s: i for i, (s, e) in enumerate(enc["offset_mapping"])}
    if point == "last":
        return [len(enc["input_ids"]) - 1]
    if point == "prompt_end":
        c = text.index("<|im_end|>", text.index("<|im_start|>user"))
        return [starts[c]]
    if point.startswith("msg_end:"):
        k, c = int(point.split(":")[1]), -1
        for _ in range(k):
            c = text.index("<|im_start|>assistant", c + 1)
        end = starts[text.index("<|im_end|>", c)]
        return list(range(end - 5, end + 1))
    raise ValueError(point)


def auroc(a, b):
    s = np.concatenate([a, b])
    r = s.argsort().argsort() + 1.0
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--point", default="prompt_end")
    ap.add_argument("--contrast", required=True, help="FIELD=A:B")
    ap.add_argument("--where", default=None, help="FIELD=VALUE,... ('none' matches a missing value)")
    ap.add_argument("--layers", default="8,16,20,24,28")
    ap.add_argument("--out", default=None, help="save results (JSON) and directions (.npz next to it)")
    a = ap.parse_args()

    import torch
    import transformers
    field, ab = a.contrast.split("=")
    A, B = ab.split(":")
    # Keep the two sides of the contrast; hold out the last quarter of tasks for testing.
    rows = [r for r in load(a.records, a.where) if side(r, field, A) or side(r, field, B)]
    tasks = sorted({r["task_id"] for r in rows})
    held = set(tasks[-max(1, len(tasks) // 4):])
    layers = [int(x) for x in a.layers.split(",")]
    print(f"{len(rows)} records, {len(tasks)} tasks, held out: {sorted(held)}")

    tok = transformers.AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        a.model, revision=a.revision, torch_dtype=torch.bfloat16, device_map="auto").eval()
    # One forward pass per record; keep the hidden state at the read point, for each chosen layer.
    X = np.zeros((len(rows), len(layers), model.config.get_text_config().hidden_size), np.float32)
    with torch.no_grad():
        for i, r in enumerate(rows):
            ids = tok(r["text"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            pos = positions(tok, r["text"], a.point)
            for j, l in enumerate(layers):
                X[i, j] = hs[l][0, pos].float().mean(0).cpu().numpy()

    y = np.array([side(r, field, A) for r in rows])
    test = np.array([r["task_id"] in held for r in rows])
    # Random-direction baseline: 500 random unit vectors, same test.
    rng = np.random.default_rng(0)
    U = rng.standard_normal((500, X.shape[-1])).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    # Word-count baseline: token counts of the whole text, same build / test split.
    vocab, counts = {}, []
    for r in rows:
        c = Counter(tok(r["text"], add_special_tokens=False)["input_ids"])
        counts.append(c)
        for t in c:
            vocab.setdefault(t, len(vocab))
    W = np.zeros((len(rows), len(vocab)), np.float32)
    for i, c in enumerate(counts):
        for t, n in c.items():
            W[i, vocab[t]] = n
    wd = W[~test & y].mean(0) - W[~test & ~y].mean(0)
    word = auroc(W[test & y] @ wd, W[test & ~y] @ wd)

    results, dirs = {"contrast": a.contrast, "where": a.where, "point": a.point, "held_out_tasks": sorted(held),
                     "word_count_auroc": round(float(word), 3), "layers": {}}, {}
    print(f"word-count AUROC {word:.2f}")
    for j, l in enumerate(layers):
        # Direction = mean(side A) - mean(side B) on build tasks; score held-out records along it.
        v = X[~test & y, j].mean(0) - X[~test & ~y, j].mean(0)
        u = v / np.linalg.norm(v)
        model_auc = auroc(X[test & y, j] @ u, X[test & ~y, j] @ u)
        rand = [auroc(X[test & y, j] @ w, X[test & ~y, j] @ w) for w in U]
        results["layers"][l] = {"auroc": round(float(model_auc), 3), "random_p95": round(float(np.percentile(rand, 95)), 3)}
        dirs[f"h{l}"] = v
        print(f"h{l}: AUROC {model_auc:.2f}  random p95 {np.percentile(rand, 95):.2f}")
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
        np.savez(a.out.rsplit(".", 1)[0] + "_directions.npz", **dirs)


if __name__ == "__main__":
    main()
