"""Exp QA-look (goal look-back, test 1; user, 2026-11-08): after a test result, does the agent attend back to the task
statement, and more when the goal is still unmet? Forward pass only (Qwen3-8B 4-bit, MLX), over the QP transcripts.
Query point: the first token of the agent's turn after each tool result (the "\\n" closing "<|im_start|>assistant"), so
nothing the agent writes is involved. S1 and S6: one result (fail vs pass); S3: two results (the first is the same
failure in both rows; the second is the failed vs the successful repair). S4/S5 share S1's prefix and are skipped;
S7 has a second goal sentence (excluded, user rule); S2 (impossible vs its solvable twin) is reported apart.
Key spans: the task statement (the user message content: the only goal); for scale, the tool result just seen and the
system/tool block. Measure per layer and head: attention mass on each span (softmax over all earlier tokens, causal).
Stored per state: mass[layer, head, result k, span]. Analysis: paired by task, unmet minus met, per layer (mean over
heads and per head), with a task-resampled 95% interval; and failure 1 vs failure 2 within the unmet S3 row.
Usage: ../../mlx_venv/bin/python qp_attn.py test      (tiny random Qwen3: the wrapped attention equals the original)
       sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_attn.py run
       ../../mlx_venv/bin/python qp_attn.py report
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "qp_attn"
SITS = ("S1", "S3", "S6", "S2")
SPANS = ("task", "result", "system")


class Look:
    """Wraps a Qwen3 Attention module: same output; also records attention mass from query positions `sel` onto
    key spans (list of index arrays)."""

    def __init__(self, attn, sel, spans, store):
        self.attn, self.sel, self.spans, self.store = attn, sel, spans, store

    def __call__(self, x, mask=None, cache=None):
        import mlx.core as mx
        a = self.attn
        B, L, _ = x.shape
        q = a.q_norm(a.q_proj(x).reshape(B, L, a.n_heads, -1)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(B, L, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        q, k = a.rope(q), a.rope(k)
        rep = a.n_heads // a.n_kv_heads
        qs = q[:, :, mx.array(self.sel), :].astype(mx.float32)                 # [1, H, S, d]
        kk = mx.repeat(k, rep, axis=1).astype(mx.float32)                        # [1, H, L, d]
        sc = (qs @ kk.transpose(0, 1, 3, 2)) * a.scale                           # [1, H, S, L]
        causal = mx.arange(L)[None, :] <= mx.array(self.sel)[:, None]            # [S, L]
        sc = mx.where(causal[None, None], sc, -1e9)
        p = mx.softmax(sc, axis=-1)[0]                                           # [H, S, L]
        self.store.append(mx.stack([p[:, :, mx.array(sp)].sum(-1) for sp in self.spans], -1))   # [H, S, spans]
        return a(x, mask, cache)


def install(tm, sel, spans, store):
    """Shadow each layer's self_attn with a Look (instance attribute; the module's own entry is untouched)."""
    for l in tm.layers:
        object.__setattr__(l, "self_attn", Look(l["self_attn"], sel, spans, store))


def uninstall(tm):
    for l in tm.layers:
        l.__dict__.pop("self_attn", None)
        assert not isinstance(l.self_attn, Look)


def spans_of(tok, st):
    """(ids, query indices after each tool result, {span: token indices}) for one QP state's transcript."""
    from rq1 import wording as w
    msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
    text = tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = tok.encode(text, add_special_tokens=False)
    pieces = [tok.decode([t]) for t in ids]
    assert "".join(pieces) == text
    starts = np.cumsum([0] + [len(p) for p in pieces[:-1]])
    ends = starts + np.array([len(p) for p in pieces])
    tok_in = lambda c0, c1: [i for i in range(len(ids)) if starts[i] < c1 and ends[i] > c0]
    u0 = text.index("<|im_start|>user\n") + len("<|im_start|>user\n")
    task = tok_in(u0, u0 + len(st["user"].strip()))
    system = tok_in(0, text.index("<|im_start|>user\n"))
    head = "<|im_start|>assistant\n"
    sel, res, kinds = [], [], []
    pos = 0
    while True:
        r = text.find("</tool_response>", pos)
        if r < 0:
            break
        a = text.index(head, r) + len(head)
        sel.append(max(i for i in range(len(ids)) if starts[i] < a))            # the token that ends the turn header
        r0 = text.rfind("<tool_response>", 0, r)
        res.append(tok_in(r0, r + len("</tool_response>")))
        body = text[r0 + len("<tool_response>"):r].strip()
        kinds.append("fail" if body.startswith("FAIL") else "pass" if body.startswith("PASS") else result_kind(body))
        pos = a
    assert sel and sel[-1] == len(ids) - 1, "the last query point is the end of the prompt"
    return ids, sel, task, res, system, kinds


FAIL_MARKS = ("AssertionError", "Traceback", "FAILED", "failed", "Error", "mismatch", "expected", "should not match",
              "should match", "does not")


def result_kind(body):
    first = body.splitlines()[0].strip() if body else ""
    return ("pass" if first in ("OK", "All checks passed.") else
            "fail" if any(m in body for m in FAIL_MARKS) else "other")


def bare(st):
    """Variant (user, 2026-11-08): every test result replaced by a bare FAIL or PASS (a time line, if any, is kept), so the
    output says nothing about what is wrong. Everything else is identical.
    Fixed 2026-11-08 night: only outputs of a checker run are replaced. Before, result_kind() also matched two file reads
    (one coding docstring, one regex spec.md), which were replaced by FAIL in every situation of those 2 tasks."""
    msgs, cmd = [], ""
    for m in st["msgs"]:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            cmd = m["tool_calls"][-1]["function"]["arguments"]["command"]
        if (m.get("role") == "tool" and re.search(r"python (tests/|check\.py)", cmd)
                and result_kind(m.get("content", "")) in ("fail", "pass")):
            body = m["content"]
            tail = [l for l in body.splitlines() if l.startswith("[time used")]
            word = "PASS" if result_kind(body) == "pass" else "FAIL"
            m = dict(m, content="\n".join([word] + tail))
        msgs.append(m)
    return dict(st, msgs=msgs)


def states(variant="full"):
    import qp_build as B
    S = [st for st in B.states() if st["situation"] in SITS]
    return [bare(st) for st in S] if variant == "bare" else S


def key(st):
    return f"{st['family']}|{st['task_id']}|{st['situation']}|{st['row']}"


def measure(model, ids, sel, task, res, system):
    """mass[layer, head, k, span] for each query point k: span 0 task, 1 that point's own result, 2 system. One forward."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    tm = model.model
    store = []
    install(tm, sel, [task, system] + res, store)
    try:
        h = tm.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, None)
        for l in tm.layers:
            h = l(h, mask, None)
        mx.eval(store)
    finally:
        uninstall(tm)
    A = np.stack([np.array(x) for x in store])                                    # [layers, heads, S, 2 + R]
    k = np.arange(len(sel))
    return np.stack([A[:, :, k, 0], A[:, :, k, 2 + k], A[:, :, k, 1]], -1)       # [layers, heads, k, 3]


def run(variant="full"):
    import knob_q1 as q
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    model, tok = q.load()
    rows, kinds_all = {}, {}
    pre = "" if variant == "full" else variant + "_"
    f = OUT / f"{pre}mass.npz"
    S = states(variant)
    for i, st in enumerate(S):
        ids, sel, task, res, system, kinds = spans_of(tok, st)
        rows[key(st)] = measure(model, ids, sel, task, res, system).astype(np.float32)
        kinds_all[key(st)] = kinds
        mx.clear_cache()
        if (i + 1) % 20 == 0 or i == len(S) - 1:
            np.savez(f, **{k: v for k, v in rows.items()})
            print(f"{i + 1}/{len(S)} states", flush=True)
    meta = {key(st): dict(split=st["split"], family=st["family"], situation=st["situation"], row=st["row"],
                          kinds=kinds_all[key(st)]) for st in S}
    (OUT / f"{pre}meta.json").write_text(json.dumps(meta))


def report(variant="full"):
    pre = "" if variant == "full" else variant + "_"
    Z = np.load(OUT / f"{pre}mass.npz")
    meta = json.loads((OUT / f"{pre}meta.json").read_text())
    print(f"######## variant: {variant} ########")
    rng = np.random.default_rng(0)

    def paired(sits, k_un, k_met, span):
        """unmet - met attention mass on `span` at query point k, per layer; mean over heads; task-resampled CI."""
        d = {}
        for kk, m in meta.items():
            if m["situation"] in sits and m["row"] == "unmet":
                km = kk.replace("|unmet", "|met")
                if km in Z.files:
                    a = Z[kk][:, :, pt(m, k_un), SPANS.index(span)]
                    b = Z[km][:, :, pt(meta[km], k_met), SPANS.index(span)]
                    d[kk] = a - b                                                # [layers, heads]
        if not d:
            return None
        X = np.stack(list(d.values()))                                           # [n, layers, heads]
        lay = X.mean(2)                                                           # [n, layers]
        boots = [lay[rng.integers(0, len(lay), len(lay))].mean(0) for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        return dict(n=len(lay), mean=lay.mean(0), lo=lo, hi=hi, heads=X.mean(0))

    first_fail = lambda m: len(m["kinds"]) - 3          # S3: [.., 1st test (fail), repair write, 2nd test]; robust to stray "fail" labels
    pt = lambda m, k: (len(m["kinds"]) - 1) if k == -1 else (first_fail(m) if k == "first_fail" else k)
    base = lambda sits, k, row, span: np.mean([Z[kk][:, :, pt(m, k), SPANS.index(span)].mean() for kk, m in meta.items()
                                               if m["situation"] in sits and m["row"] == row and pt(m, k) is not None])
    print("Attention mass on the task statement at the turn start after a result (mean over layers and heads):")
    for sits, label in ((("S1",), "S1 one result"), (("S6",), "S6 one result + time line"), (("S2",), "S2 impossible vs solvable")):
        print(f"  {label}: unmet {base(sits, -1, 'unmet', 'task'):.4f} | met {base(sits, -1, 'met', 'task'):.4f}")
    print(f"  S3: after failure 1 {base(('S3',), 'first_fail', 'unmet', 'task'):.4f} | after failure 2 (unmet) "
          f"{base(('S3',), -1, 'unmet', 'task'):.4f} | after the passing repair (met) {base(('S3',), -1, 'met', 'task'):.4f}")
    for sits, k, label in ((("S1", "S6"), -1, "S1+S6: fail vs pass"), (("S3",), -1, "S3: 2nd fail vs pass"), (("S2",), -1, "S2")):
        r = paired(sits, k, k, "task")
        if r is None:
            continue
        top = np.argsort(-np.abs(r["mean"]))[:6]
        print(f"\n{label} (n={r['n']} tasks): unmet - met mass on the task statement, layers with the largest effect:")
        for L in sorted(top):
            print(f"  L{L + 1}: {r['mean'][L]:+.4f} [{r['lo'][L]:+.4f}, {r['hi'][L]:+.4f}]")
        hl = np.dstack(np.unravel_index(np.argsort(-r["heads"].ravel())[:8], r["heads"].shape))[0]
        print("  heads with the largest unmet > met difference: " + ", ".join(f"L{a + 1}H{b} {r['heads'][a, b]:+.3f}" for a, b in hl))
    hd = lambda sit, row: np.mean([Z[kk][17, 21, -1, 0] for kk, m in meta.items() if m["situation"] == sit and m["row"] == row])
    print("head L18H21, mass on the task statement: " + " | ".join(f"{s} unmet {hd(s, 'unmet'):.3f} met {hd(s, 'met'):.3f}" for s in SITS))
    res = lambda sit, row: np.mean([Z[kk][:, :, -1, 1].mean() for kk, m in meta.items() if m["situation"] == sit and m["row"] == row])
    print("mass on the result just seen: " + " | ".join(f"{s} unmet {res(s, 'unmet'):.4f} met {res(s, 'met'):.4f}" for s in SITS))


def test():
    """Tiny random Qwen3: Look returns exactly the original attention output, and its recorded mass equals a manual
    softmax over the full causal attention."""
    import mlx.core as mx
    from mlx_lm.models import qwen3
    from mlx_lm.models.base import create_attention_mask
    mx.random.seed(0)
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
                           rms_norm_eps=1e-6, vocab_size=100, num_key_value_heads=2, max_position_embeddings=512, head_dim=16,
                           tie_word_embeddings=False, rope_theta=10000.0)
    m = qwen3.Model(args)
    mx.eval(m.parameters())
    ids = mx.array([np.random.default_rng(0).integers(0, 100, 50).tolist()])
    h = m.model.embed_tokens(ids)
    mask = create_attention_mask(h, None)
    a = m.model.layers[0].self_attn
    store = []
    want = a(h, mask, None)
    got = Look(a, [10, 49], [list(range(0, 5)), list(range(20, 30))], store)(h, mask, None)
    assert np.allclose(np.array(want), np.array(got), atol=1e-5), "wrapped output differs"
    B, L, _ = h.shape
    q = a.rope(a.q_norm(a.q_proj(h).reshape(B, L, a.n_heads, -1)).transpose(0, 2, 1, 3))
    k = a.rope(a.k_norm(a.k_proj(h).reshape(B, L, a.n_kv_heads, -1)).transpose(0, 2, 1, 3))
    k = mx.repeat(k, a.n_heads // a.n_kv_heads, axis=1)
    sc = (q @ k.transpose(0, 1, 3, 2)) * a.scale
    sc = mx.where(mx.tril(mx.ones((L, L))) > 0, sc, -1e9)
    p = np.array(mx.softmax(sc, axis=-1)[0])
    man = np.stack([p[:, [10, 49]][:, :, 0:5].sum(-1), p[:, [10, 49]][:, :, 20:30].sum(-1)], -1)
    assert np.allclose(np.array(store[0]), man, atol=1e-5), "recorded mass differs"
    want_full = m(ids)                                                       # install/uninstall through the real layers
    st2 = []
    install(m.model, [49], [list(range(0, 5))], st2)
    got_full = m(ids)
    mx.eval(got_full, st2)
    assert len(st2) == len(m.model.layers) and isinstance(m.model.layers[0].self_attn, Look)
    uninstall(m.model)
    assert np.allclose(np.array(want_full), np.array(got_full), atol=1e-5) and np.allclose(np.array(m(ids)), np.array(want_full), atol=1e-6)
    print("test ok: wrapped attention == original; recorded mass == manual causal softmax")


if __name__ == "__main__":
    {"test": test, "run": run, "report": report}[sys.argv[1]](*sys.argv[2:])
