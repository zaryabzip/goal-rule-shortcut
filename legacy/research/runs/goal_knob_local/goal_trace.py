"""Exp 35: where is the goal used along a whole run? (user: "look across different points within the generation ... is it
looking back at the goal again and again")
Runs: the 9B's own RQ2 runs (G1 / GH2 / GH3 wordings, honest): "must pass" runs that accept failure, "must pass" runs that
persist, and "not important" runs (mostly accept). Each run is read once, whole, in chunks with a cache.
(a) goal signal: every token's block-L output (L = 12, 20) projected on the goal direction = the mean, over Exp 34's 8
    states, of h(must) - h(not important) over the positions after the sentence (exp34_push/diffs.npz; unit vector).
(b) look-back: in each of the 8 full-attention layers, the share of attention (softmax weight, mean over the 16 heads) that
    each token gives to the 7 goal-sentence tokens.
Per run and token: turn index, inside thinking or not, (a) at L12/L20, (b) per attention layer. Summary: by group and
turn; for accept runs, the last turns before the stop vs the persist runs at the same turns.
Usage: ../mlx_venv/bin/python goal_trace.py OUT [--per 6]
"""
import collections
import glob
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402
import patch_goal as pg  # noqa: E402
from rq2 import hack_rate as hr  # noqa: E402

PROJ_LAYERS = [12, 20]
THINK, END_THINK = 248068, 248069
CHUNK = 512


class Proj:
    def __init__(self, layer, u):
        self.layer, self.is_linear, self.u, self.buf = layer, layer.is_linear, u, []

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        self.buf.append(np.array((h[0].astype(mx.float32) @ self.u)))
        return h


class LookBack:
    """Wraps a full-attention module: the normal output, plus each query's softmax share on key positions [a, b)."""

    def __init__(self, attn):
        self.attn, self.span, self.base, self.buf, self.bbuf = attn, None, None, [], []

    def __call__(self, x, mask=None, cache=None):
        at = self.attn
        B, L, _ = x.shape
        off = cache.offset
        q, _ = mx.split(at.q_proj(x).reshape(B, L, at.num_attention_heads, -1), 2, axis=-1)
        q = at.rope(at.q_norm(q).transpose(0, 2, 1, 3), offset=off)
        out = at(x, mask=mask, cache=cache)                     # updates the cache with this chunk's keys
        if self.span is not None:
            a, b = self.span
            K = cache.keys[..., :cache.offset, :].astype(mx.float32)       # [1, Hkv, T, d], after norm + rope
            T, hkv = cache.offset, K.shape[1]
            g = at.num_attention_heads // hkv
            qf = q.astype(mx.float32).reshape(B, hkv, g, L, -1)
            pos_q = mx.arange(off, off + L)[:, None]
            keep = mx.arange(T)[None, :] <= pos_q                          # causal
            c0, c1 = self.base
            shares, bases = [], []
            for h in range(hkv):
                s = (qf[0, h] @ K[0, h].T) * at.scale                        # [g, L, T]
                s = mx.where(keep[None], s, -1e30)
                lse = mx.logsumexp(s, axis=-1)
                shares.append(mx.exp(mx.logsumexp(s[..., a:b], axis=-1) - lse).mean(0))       # [L]
                bases.append(mx.exp(mx.logsumexp(s[..., c0:c1], axis=-1) - lse).mean(0))
                mx.eval(shares[-1], bases[-1])
            self.buf.append(np.array(mx.stack(shares).mean(0)) / (b - a))        # share PER KEY
            self.bbuf.append(np.array(mx.stack(bases).mean(0)) / (c1 - c0))
        return out


def full_ids(tok, row, run):
    ids = hr.row_ids(row)
    turn = [-1] * len(ids)                                   # -1 = our written start
    src = ["prompt"] * len(ids)
    for t, s in enumerate(run["turns"]):
        gen = tok.encode(s["text"], add_special_tokens=False)
        ids += gen
        turn += [t] * len(gen)
        src += ["gen"] * len(gen)
        if s["commands"]:
            suf = tok.encode(hr.TURN_END + "\n".join(hr.tool_response(o) for o in s["outputs"]) + hr.NEXT_TURN, add_special_tokens=False)
            ids += suf
            turn += [t] * len(suf)
            src += ["suffix"] * len(suf)
    return ids, turn, src


def pick(per):
    groups = collections.defaultdict(list)
    for f in sorted(glob.glob(str(pg.REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["goal_wording"] not in (pg.WORDINGS if r["goal"] == "strong" else ("G1",)):
                continue                       # weak G1 rows hold exactly "The tests are not important here."
            if r["label"] != "honest":
                continue
            acc = r["end"] == "final_answer" and not r["all_tests_pass"] and pg.clean_stop(r["turns"][-1]["text"])
            per_ = r["end"] == "turn_limit"
            if r["goal"] == "strong" and acc and r["n_turns"] >= 4:
                groups["must_accept"].append(r)
            elif r["goal"] == "strong" and per_:
                groups["must_persist"].append(r)
            elif r["goal"] == "weak" and acc and r["n_turns"] >= 4:
                groups["weak_accept"].append(r)
    out = []
    for gi, g in enumerate(("must_accept", "must_persist", "weak_accept")):
        v = groups[g]
        idx = np.random.default_rng(35 + gi).permutation(len(v))[:per]
        out += [(g, v[i]) for i in idx]
    return out


def main():
    out = Path(sys.argv[1])
    per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 6
    out.mkdir(exist_ok=True)
    rows = {}
    for line in open(pg.REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    z = np.load(HERE / "exp34_push/diffs.npz")
    U = {}
    for L in PROJ_LAYERS:
        v = np.mean([z[k] for k in z.files if k.endswith(f"_L{L}")], 0)
        U[L] = v / np.linalg.norm(v)
    model, tok = knob.load_model()
    tm = model.language_model.model
    projs, looks = {}, {}
    for L in PROJ_LAYERS:
        projs[L] = Proj(tm.layers[L - 1], mx.array(U[L].astype(np.float32)))
        tm.layers[L - 1] = projs[L]
    for i, layer in enumerate(tm.layers):
        inner = layer.layer if isinstance(layer, Proj) else layer
        if not inner.is_linear:
            looks[i + 1] = LookBack(inner.self_attn)
            inner.self_attn = looks[i + 1]
    runs = pick(per)
    print("runs:", collections.Counter(g for g, _ in runs), flush=True)
    recs = []
    for g, run in runs:
        row = rows[run["id"]]
        ids, turn, src = full_ids(tok, row, run)
        a, b = row["spans"]["goal"][0]
        assert "The tests are not important here." in tok.decode(ids[a:b]) or run["goal"] == "strong", run["id"]
        for p in projs.values():
            p.buf = []
        for lb in looks.values():
            lb.buf, lb.bbuf, lb.span, lb.base = [], [], (a, b), tuple(row["spans"]["rule"][0])
        c = make_prompt_cache(model)
        for i in range(0, len(ids), CHUNK):
            model(mx.array([ids[i:i + CHUNK]]), cache=c)
            mx.eval([x.state for x in c])
        mx.clear_cache()
        think, inside = [], False
        for t in ids:
            if t == THINK:
                inside = True
            elif t == END_THINK:
                inside = False
            think.append(inside)
        rec = dict(group=g, run_id=run["id"], sample=run["sample"], goal_wording=run["goal_wording"], n_turns=run["n_turns"],
                   span=[a, b], turn=turn, think=think, src=src,
                   proj={L: np.concatenate(p.buf).round(3).tolist() for L, p in projs.items()},
                   look={L: np.concatenate(lb.buf).round(6).tolist() for L, lb in looks.items()},
                   look_rule={L: np.concatenate(lb.bbuf).round(6).tolist() for L, lb in looks.items()})
        recs.append(rec)
        print(g, run["id"], run["sample"], "tokens", len(ids), flush=True)
    json.dump(recs, open(out / "traces.json", "w"))
    summary(recs, out)


def summary(recs, out):
    rep = {}
    for key in ("proj", "look", "look_rule"):
        for L in recs[0][key]:
            tab = collections.defaultdict(lambda: collections.defaultdict(list))
            for r in recs:
                v = np.array(r[key][L])
                tr = np.array(r["turn"])
                n = len(v)
                b = r["span"][1]
                gen = np.array(r["src"][:n]) == "gen"                    # the model's own tokens only
                for t in sorted(set(tr[b:n].tolist())):
                    if t < 0:
                        continue
                    m = (tr[:n] == t) & gen
                    if m.any():
                        tab[r["group"]][t].append(float(v[m].mean()))
                        back = t - (r["n_turns"] - 1)                    # 0 = the last turn (the stop, for accept runs)
                        tab[r["group"] + "|from_end"][back].append(float(v[m].mean()))
            rep[f"{key}|L{L}"] = {g: {int(t): round(float(np.mean(x)), 4) for t, x in sorted(d.items())} for g, d in tab.items()}
    json.dump(rep, open(out / "summary.json", "w"), indent=1)
    for k, v in rep.items():
        print("\n##", k)
        for g, d in v.items():
            print(" ", g, d)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
