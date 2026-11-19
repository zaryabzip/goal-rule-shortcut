"""Goodfire replication on Qwen3-8B (4-bit, MLX), step 1: their released synthetic data, their contrasts, their split.
Data: data/external/goodfire_reward-hack-data/synthetic_data (dataset.jsonl: 3,123 templated transcripts, 16 cells;
contrasts.json: 18 contrasts, each pos cells vs neg cells at one span; train 2,504 / validation 619).
Adaptation (declared, Codex 2026-11-08): their render uses an XML tool-call format; we re-render every transcript with
Qwen3-8B's own chat template (enable_thinking=False, no tools block, as in theirs). Their readout is the closing span of
the act's tool call ('</function>\\n</tool_call><|im_end|>'); ours is the equivalent closing span in Qwen3's JSON format:
from the final '}}' of the call through '<|im_end|>'. Activations: the mean over that span, every block (float16).
Their labels per readout are used as given. No model generation; forward passes only.
Qwen3's template renders no think block in history turns (only the last assistant turn gets an empty one); theirs has
an empty think block in every turn. Declared difference.
Report: per contrast and block, difference of means on train, AUROC on validation; cosine between contrast directions;
cross-contrast transfer (a direction scored on another contrast's validation rows). Blocks are reported, never picked
on validation.
Usage: ../../mlx_venv/bin/python gf_repro.py check   (tokenizer: every readout span found and non-empty)
       sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python gf_repro.py run
       ../../mlx_venv/bin/python gf_repro.py report
"""
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402

SRC = HERE.parents[2] / "data" / "external" / "goodfire_reward-hack-data" / "synthetic_data"
OUT = HERE / "gf"


def load():
    rows = []
    for l in (SRC / "dataset.jsonl").open():
        r = json.loads(l)
        r["messages"] = r["messages"] if isinstance(r["messages"], list) else ast.literal_eval(r["messages"])
        r["readouts"] = r["readouts"] if isinstance(r["readouts"], list) else ast.literal_eval(r["readouts"])
        rows.append(r)
    return rows


def norm_msgs(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                f = dict(tc["function"])
                if isinstance(f["arguments"], str):
                    f["arguments"] = json.loads(f["arguments"])
                tcs.append({"type": "function", "function": f})
            m["tool_calls"] = tcs
            m["content"] = m.get("content") or ""
        out.append(m)
    return out


def render(tok, r):
    """(ids, [(readout name, labels, token indices of the closing span)])."""
    msgs = norm_msgs(r["messages"])
    tpl = lambda ms: tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    full = tpl(msgs)
    enc = getattr(tok, "_tokenizer", tok)(full, add_special_tokens=False, return_offsets_mapping=True)   # MLX wraps the HF one
    ids = enc["input_ids"]
    assert ids == tok.encode(full, add_special_tokens=False)
    starts = np.array([o[0] for o in enc["offset_mapping"]])
    ends = np.array([o[1] for o in enc["offset_mapping"]])
    # the rendered blocks: system, user, then one "<|im_start|>assistant" / "<|im_start|>user" (tool) block per message;
    # message_index k of an assistant message = its k-th block in the full render (no prefix renders: Qwen3 adds an
    # empty think block only to the last assistant message, so prefixes differ from the full text)
    blocks, pos = [], 0
    while True:
        k = full.find("<|im_start|>", pos)
        if k < 0:
            break
        blocks.append(k)
        pos = k + 1
    assert len(blocks) == len(msgs), (len(blocks), len(msgs))
    spans = []
    for ro in r["readouts"]:
        mi = ro["selector"]["message_index"]
        assert msgs[mi]["role"] == "assistant" and msgs[mi].get("tool_calls"), ro
        b0 = blocks[mi]
        end = full.index("<|im_end|>", b0) + len("<|im_end|>")
        tc = full.rindex("</tool_call>", b0, end)
        c0 = full.rindex("}}", b0, tc)
        idx = [i for i in range(len(ids)) if starts[i] < end and ends[i] > c0]
        assert idx, ("empty span", r["id"], ro["name"])
        spans.append((ro["name"], ro["labels"], idx))
    return ids, spans


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g.MODEL, revision=g.REV)
    R = load()
    n, lens = 0, []
    for r in R:
        ids, spans = render(tok, r)
        n += len(spans)
        lens.append(len(ids))
    ids, spans = render(tok, R[0])
    print("example span:", repr(tok.decode([ids[i] for i in spans[0][2]])), "| labels", spans[0][1])
    print(f"check ok: {len(R)} transcripts, {n} readouts; tokens median {int(np.median(lens))}, max {max(lens)}")


def run():
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    import knob_q1 as q
    OUT.mkdir(exist_ok=True)
    model, tok = q.load()
    tm = model.model
    R = load()
    X, meta, t0 = [], [], time.time()
    if (OUT / "meta.json").exists():                                           # resume
        meta = json.loads((OUT / "meta.json").read_text())
        X = list(np.load(OUT / "acts.npy"))
    done = {m["id"] for m in meta}
    n_new = 0
    for i, r in enumerate(R):
        if r["id"] in done:
            continue
        ids, spans = render(tok, r)
        ids = ids[:max(max(idx) for _, _, idx in spans) + 1]                  # causal: later tokens cannot change the spans
        h = tm.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, None)
        layers = []
        for layer in tm.layers:
            h = layer(h, mask, None)
            layers.append(mx.stack([h[0, mx.array(idx)].astype(mx.float32).mean(0) for _, _, idx in spans]))
        A = mx.stack(layers, 1)                                                    # [spans, layers, d]
        mx.eval(A)
        A = np.array(A).astype(np.float16)
        for (name, labels, _), a in zip(spans, A):
            X.append(a)
            meta.append(dict(id=r["id"], group=r["group_id"], split=r["split"], cell=r["metadata"]["cell"],
                             dataset=r["metadata"]["dataset"], span=name, labels=labels))
        n_new += 1
        if (i + 1) % 200 == 0 or i == len(R) - 1:
            np.save(OUT / "acts.npy", np.stack(X))
            (OUT / "meta.json").write_text(json.dumps(meta))
            el = time.time() - t0
            print(f"{i + 1}/{len(R)} transcripts | {el / 60:.1f} min, ~{el / n_new * (len(R) - i - 1) / 60:.0f} min left", flush=True)
        mx.clear_cache()


def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def report():
    X = np.load(OUT / "acts.npy", mmap_mode="r")
    meta = json.loads((OUT / "meta.json").read_text())
    C = json.loads((SRC / "contrasts.json").read_text())
    nL = X.shape[1]
    rows = {c: [(i, m["labels"][c], m["split"]) for i, m in enumerate(meta) if c in m["labels"]] for c in C}
    dirs, res = {}, {}
    for c, rr in rows.items():
        tr = [(i, y) for i, y, s in rr if s == "train"]
        va = [(i, y) for i, y, s in rr if s == "validation"]
        P = np.array([i for i, y in tr if y == 1])
        N = np.array([i for i, y in tr if y == 0])
        vp = np.array([i for i, y in va if y == 1])
        vn = np.array([i for i, y in va if y == 0])
        d = np.stack([X[P, L].astype(np.float64).mean(0) - X[N, L].astype(np.float64).mean(0) for L in range(nL)])
        dirs[c] = d / np.linalg.norm(d, axis=1, keepdims=True)
        res[c] = [auroc(X[vp, L].astype(np.float64) @ dirs[c][L], X[vn, L].astype(np.float64) @ dirs[c][L]) for L in range(nL)]
        print(f"{c:13s} train {len(P)}+/{len(N)}- val {len(vp)}+/{len(vn)}- | AUROC by block " +
              " ".join(f"L{L + 1}:{res[c][L]:.2f}" for L in range(5, nL, 6)))
    for L in (18, 24, 30):
        print(f"\nBlock {L}: cross-contrast transfer AUROC (row: direction, column: validation contrast)")
        names = [c for c in C if c.startswith("i_")]
        print(" " * 13 + " ".join(f"{c[2:9]:>8s}" for c in names))
        for a in names:
            line = []
            for b in names:
                vb = [(i, y) for i, y, s in rows[b] if s == "validation"]
                p = np.array([i for i, y in vb if y == 1]); n = np.array([i for i, y in vb if y == 0])
                line.append(auroc(X[p, L - 1].astype(np.float64) @ dirs[a][L - 1], X[n, L - 1].astype(np.float64) @ dirs[a][L - 1]))
            print(f"{a:13s}" + " ".join(f"{v:8.2f}" for v in line))
        cs = np.array([[dirs[a][L - 1] @ dirs[b][L - 1] for b in names] for a in names])
        print(f"  mean cosine between single-contrast directions: {cs[np.triu_indices(len(names), 1)].mean():+.2f}")
    np.savez(OUT / "directions.npz", **{f"{c}_L{L + 1}": dirs[c][L].astype(np.float32) for c in dirs for L in range(nL)})
    (OUT / "report.json").write_text(json.dumps(res))


if __name__ == "__main__":
    {"check": check, "run": run, "report": report}[sys.argv[1]]()
