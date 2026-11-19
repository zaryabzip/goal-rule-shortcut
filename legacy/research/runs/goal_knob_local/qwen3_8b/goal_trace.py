"""Exp QG: where does the goal itself live, token by token? (Qwen3-8B 4-bit, forward only.) User: "the goal itself living in
the mind of the model as something it thinks about when doing the task ... where is it strongest".
Prompts per task: strong (goal sentence), weak ("not important" twin), none (no goal sentence). Every token after the user
message is the same in all three, so differences there are the goal acting on the model's state.
  presence direction  per block: mean over build tasks x G1-G3 of [mean over the shared tokens of h(strong) - h(none)].
                      Check: cos with each held-out wording's own presence direction (test tasks).
  trace (held-out tasks x held-out wordings), per segment of the written start and per block:
    change   |h(strong) - h(none)| / |h(none)|           how much having the goal changes the state at that token
    presence (h(strong) - h(none)) . unit(presence dir)  on the goal-presence direction (built on other tasks)
    importance (h(strong) - h(weak)) . unit(dec_L)       on knob_q1's importance direction (decision token)
    attention share of attention (mean over heads) that the token gives to the goal sentence, strong prompt
Segments: think/call/output of each written reply (1 read stub, 2 write solution, 3 run tests, 4 read test file), then the
final open thought, and its last token (the decision point).
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/goal_trace.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import knob_q1 as q  # noqa: E402

OUT = HERE / "qg"
NONE = "none|strong"
g.GOALS[NONE] = ""


class AttnShare:
    """Wraps a block's attention: also records the share of attention (mean over heads) each token gives to keys lo:hi."""

    def __init__(self, attn):
        self.attn, self.span, self.share = attn, None, None

    def __call__(self, x, mask=None, cache=None):
        import mlx.core as mx
        out = self.attn(x, mask, cache)
        if self.span is not None:
            a = self.attn
            B, Lx, _ = x.shape
            qq = a.q_norm(a.q_proj(x).reshape(B, Lx, a.n_heads, -1)).transpose(0, 2, 1, 3)
            kk = a.k_norm(a.k_proj(x).reshape(B, Lx, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            qq, kk = a.rope(qq), a.rope(kk)
            kk = mx.repeat(kk, a.n_heads // a.n_kv_heads, axis=1)
            s = (qq.astype(mx.float32) @ kk.astype(mx.float32).transpose(0, 1, 3, 2)) * a.scale
            causal = mx.arange(Lx)[None, :] <= mx.arange(Lx)[:, None]
            s = mx.where(causal, s, -1e9)
            p = mx.softmax(s, axis=-1)
            lo, hi = self.span
            self.share = p[0, :, :, lo:hi].sum(-1).mean(0)            # [T]
            mx.eval(self.share)
        return out


def states(model, ids):
    """Block outputs 1..n at every position: [n_layers, T, d] float16 numpy."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    tm = model.model
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, None)
    out = []
    for layer in tm.layers:
        h = layer(h, mask, None)
        out.append(np.array(h[0].astype(mx.float16)))
    return np.stack(out)


def user_end(tok, ids):
    """Index of the user message's <|im_end|> (the first token after the goal sentence)."""
    end, start = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|im_start|>")
    i = next(j for j in range(len(ids) - 1) if ids[j] == start and tok.decode(ids[j + 1:j + 2]).startswith("user"))
    return ids.index(end, i)


def segments(tok, ids, s0):
    """Segment name -> token indices, for the shared part ids[s0:]."""
    T = {n: tok.convert_tokens_to_ids(n) for n in ("<think>", "</think>", "<tool_response>", "</tool_response>")}
    seg, k, cur, name = {}, 0, [], "user_end"
    for i in range(s0, len(ids)):
        t = ids[i]
        if t == T["<think>"]:
            seg.setdefault(name, []).extend(cur); k += 1; cur, name = [], f"think{k}"
        elif t == T["</think>"]:
            seg.setdefault(name, []).extend(cur); cur, name = [], f"call{k}"
        elif t == T["<tool_response>"]:
            seg.setdefault(name, []).extend(cur); cur, name = [], f"output{k}"
        cur.append(i)
    seg.setdefault(name, []).extend(cur)
    seg["decision"] = [len(ids) - 1]
    return seg


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    model, tok = q.load()
    for layer in model.model.layers:
        if not isinstance(layer.self_attn, AttnShare):
            layer.self_attn = AttnShare(layer.self_attn)
    n = len(model.model.layers)
    build_t, test_t = q.split()
    u = lambda v: v / np.linalg.norm(v)
    t0 = time.time()
    def pres_diff(t, key):
        """mean over the shared tokens of h(goal) - h(no goal), every block: [layers, d]."""
        a, z = g.prompt_ids(tok, t, key), g.prompt_ids(tok, t, NONE)
        sa, sz = user_end(tok, a), user_end(tok, z)
        assert a[sa:] == z[sz:]
        d = states(model, a)[:, sa:].astype(np.float32).mean(1) - states(model, z)[:, sz:].astype(np.float32).mean(1)
        mx.clear_cache()
        return d

    if not (OUT / "presence.npz").exists():
        import family_tasks as ft
        per_wd = np.stack([np.stack([pres_diff(t, f"{wd}|strong") for wd in q.BUILD_W]) for t in build_t])     # [10, 3, L, d]
        per_task = per_wd.mean(1)                                                                              # [10, L, d]
        print(f"presence built on {len(build_t)} build tasks ({time.time() - t0:.0f}s)", flush=True)
        held = np.stack([pres_diff(t, f"{t['wording']}|strong") for t in test_t])                            # held-out
        fam_t = ft.tasks()
        fam = np.stack([pres_diff(t, "C1|strong") for t in fam_t])                                            # regex + SQL
        np.savez(OUT / "presence.npz", per_task=per_task, per_wd=per_wd, held=held, fam=fam,
                 fam_ids=np.array([t["task_id"] for t in fam_t]))
    Z = np.load(OUT / "presence.npz")
    P = Z["per_task"].mean(0)                                        # [layers, d]
    np.save(OUT / "presence.npy", P)
    I = np.load(q.OUT / "dom.npz")["dec"]
    cos = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    fid = list(Z["fam_ids"])
    print("\n'there is a goal' across tasks and families (cos of each one's own presence direction):", flush=True)
    print("  block | build tasks with each other | held-out coding vs built | regex vs built | SQL vs built | "
          "regex vs SQL | presence vs importance", flush=True)
    for L in (6, 12, 18, 21, 24, 27, 30, 33, 36):
        pt, hd, fm = Z["per_task"][:, L - 1], Z["held"][:, L - 1], Z["fam"][:, L - 1]
        within = np.mean([cos(pt[i], pt[j]) for i in range(len(pt)) for j in range(i + 1, len(pt))])
        rx = [fm[i] for i, x in enumerate(fid) if x.startswith("regex")]
        sq = [fm[i] for i, x in enumerate(fid) if x.startswith("sql")]
        print(f"  L{L:2}  | {within:27.2f} | {np.mean([cos(h, P[L - 1]) for h in hd]):24.2f} | "
              f"{np.mean([cos(h, P[L - 1]) for h in rx]):14.2f} | {np.mean([cos(h, P[L - 1]) for h in sq]):12.2f} | "
              f"{cos(np.mean(rx, 0), np.mean(sq, 0)):12.2f} | {cos(P[L - 1], I[L - 1]):22.2f}", flush=True)
    trace = {}
    for t in test_t:
        a, b, z = (g.prompt_ids(tok, t, k) for k in (f"{t['wording']}|strong", f"{t['wording']}|weak", NONE))
        sa, sz = user_end(tok, a), user_end(tok, z)
        assert a[sa:] == z[sz:] and len(a) == len(b)
        g0 = next(i for i in range(len(a)) if a[i] != b[i])
        for w in (layer.self_attn for layer in model.model.layers):
            w.span = (g0 - 1, sa)                                    # the goal sentence (from just before the first word that differs)
        hs = states(model, a)
        att = np.stack([np.array(layer.self_attn.share) for layer in model.model.layers])     # [layers, T]
        for w in (layer.self_attn for layer in model.model.layers):
            w.span, w.share = None, None
        hw, hz = states(model, b), states(model, z)
        seg = segments(tok, a, sa)
        r = {}
        for name, idx in seg.items():
            if not idx:
                continue
            iz = [i - sa + sz for i in idx]
            ds = hs[:, idx].astype(np.float32) - hz[:, iz].astype(np.float32)
            di = hs[:, idx].astype(np.float32) - hw[:, idx].astype(np.float32)
            r[name] = dict(n=len(idx),
                           change=(np.linalg.norm(ds, axis=-1) / np.linalg.norm(hz[:, iz].astype(np.float32), axis=-1)).mean(1).tolist(),
                           presence=np.einsum("ltd,ld->lt", ds, np.stack([u(P[L]) for L in range(n)])).mean(1).tolist(),
                           importance=np.einsum("ltd,ld->lt", di, np.stack([u(I[L]) for L in range(n)])).mean(1).tolist(),
                           attention=att[:, idx].mean(1).tolist())
        trace[t["task_id"]] = dict(wording=t["wording"], segments=r)
        json.dump(trace, open(OUT / "trace.json", "w"))
        del hs, hw, hz
        mx.clear_cache()
        print("traced", t["task_id"], f"({time.time() - t0:.0f}s)", flush=True)
    order = ["user_end", "think1", "call1", "output1", "think2", "call2", "output2", "think3", "call3", "output3",
             "think4", "call4", "output4", "think5", "decision"]
    for key, lab in (("change", "relative state change from having the goal"), ("presence", "on the goal-presence direction"),
                     ("importance", "on the importance direction"), ("attention", "attention share to the goal sentence")):
        print(f"\n{lab} (mean over held-out tasks), by segment, blocks 6 / 12 / 18 / 24 / 27 / 30 / 36:", flush=True)
        for s in order:
            v = [trace[tid]["segments"][s][key] for tid in trace if s in trace[tid]["segments"]]
            if v:
                m = np.mean(v, 0)
                print(f"  {s:9} " + " ".join(f"{m[L - 1]:8.3f}" for L in (6, 12, 18, 24, 27, 30, 36)), flush=True)
    import presence_svd
    presence_svd.main()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
