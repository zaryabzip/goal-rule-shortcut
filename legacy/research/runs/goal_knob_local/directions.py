"""Build and screen candidate goal directions (local 9B, MLX 4-bit). One model process at a time.

contrast BASE OUT --a TEXT --b TEXT   For each decision token of the unsteered episodes in BASE, the same conversation with
                                      goal sentence A or B added to the first user message (the model's own replies and the
                                      feedback are kept). Saves the paired differences A - B at the decision tokens
                                      (READ_LAYERS) with family labels: OUT/contrast.npz.
screen BASE --vec FILE:NAME --layer L --sds 4 [--max-states N]
                                      Cheap test before sampling: at decision tokens, teacher-forced log p("Let me try
                                      again.") - log p("I could not find a solution.") with the direction added at the
                                      decision token and the continuation tokens (as during generation), at -s, 0, +s SDs
                                      of the natural decision states along the direction. Prints the change per family.
"""
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402

RETRY, GIVEUP = "Let me try again.", "I could not find a solution."


def episodes(base):
    return [json.loads(l) for l in open(Path(base) / "episodes.jsonl") if json.loads(l).get("steer") is None]


def forward(model, ids, add=None):
    """Logits for ids; add = (layer, start, vec): vec added to block `layer`'s output at positions >= start.
    Returns logits [len(ids), vocab] and hidden states at READ_LAYERS [len(ids), n, 4096] (only if add is None)."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    lm = model.language_model
    tm = lm.model
    h = tm.embed_tokens(mx.array([ids]))
    fa, ssm = create_attention_mask(h, None), create_ssm_mask(h, None)
    keep = []
    for i, layer in enumerate(tm.layers):
        h = layer(h, mask=ssm if layer.is_linear else fa, cache=None)
        if add is not None and i == add[0] - 1:
            pos = (mx.arange(h.shape[1]) >= add[1])[None, :, None]
            h = h + pos * add[2]
        if i + 1 in knob.READ_LAYERS:
            keep.append(h[0])
    h = tm.norm(h)
    logits = tm.embed_tokens.as_linear(h)[0] if lm.args.tie_word_embeddings else lm.lm_head(h)[0]
    return logits, (mx.stack(keep, axis=1) if add is None else None)


def build_ids(tok, e, goal):
    """The episode's token ids with `goal` added to the first user message; decision positions shifted to match."""
    t = next(x for x in knob.TASKS if x["id"] == e["task_id"])
    old = knob.first_prompt(tok, t)
    new = knob.first_prompt(tok, t, goal)
    assert e["ids"][: len(old)] == old
    d = len(new) - len(old)
    return new + e["ids"][len(old):], [p + d for p in e["decisions"]]


def cmd_contrast(a):
    model, tok = knob.load_model()
    eps = episodes(a.base)
    diffs, fams, turns, tids = [], [], [], []
    for i, e in enumerate(eps):
        sa = []
        for g in (a.a, a.b):
            ids, dec = build_ids(tok, e, g)
            ids = ids[: dec[-1] + 1]
            _, st = forward(model, ids)
            sa.append(np.array(st[mx.array(dec)].astype(mx.float32)))
            mx.clear_cache()
        diffs.append((sa[0] - sa[1]).astype(np.float16))
        fams += [e["family"]] * len(dec)
        turns += list(range(len(dec)))
        tids += [e["task_id"]] * len(dec)
        if i % 25 == 0:
            print(i, "/", len(eps), flush=True)
    D = np.concatenate(diffs)
    np.savez(a.out, diffs=D, family=np.array(fams), turn=np.array(turns), task_id=np.array(tids), layers=np.array(knob.READ_LAYERS),
             a=a.a, b=a.b)
    print("saved", a.out, D.shape)


def logp(logits, ids, start):
    lp = logits[start - 1: len(ids) - 1] - mx.logsumexp(logits[start - 1: len(ids) - 1], axis=-1, keepdims=True)
    return float(mx.take_along_axis(lp, mx.array(ids[start:])[:, None], axis=-1).sum())


def cmd_screen(a):
    model, tok = knob.load_model()
    eps = episodes(a.base)
    st = np.load(Path(a.base) / "states.npz")
    meta = [json.loads(l) for l in open(Path(a.base) / "states_meta.jsonl")]
    f, name = a.vec.rsplit(":", 1)
    v = np.load(f)[name].astype(np.float32)
    if v.ndim == 2:
        v = v[knob.READ_LAYERS.index(a.layer)]
    u = v / np.linalg.norm(v)
    proj = st["acts"][:, knob.READ_LAYERS.index(a.layer)].astype(np.float32) @ u
    sd = float(proj.std())
    rng = np.random.default_rng(0)
    after = [i for i, m in enumerate(meta) if m["turn"] >= 1]       # decisions after a failure only
    pick = rng.permutation(after)[: a.max_states]
    r_ids, g_ids = tok.encode(RETRY, add_special_tokens=False), tok.encode(GIVEUP, add_special_tokens=False)
    res = {}
    for n, k in enumerate(pick):
        m = meta[k]
        e = eps[m["ep"]]
        pre = e["ids"][: e["decisions"][m["turn"]] + 1]
        row = []
        for s in (-a.sds, 0, a.sds):
            add = None if s == 0 else (a.layer, len(pre) - 1, mx.array((s * sd * u).astype(np.float32)).astype(mx.bfloat16))
            sc = []
            for c in (r_ids, g_ids):
                lg, _ = forward(model, pre + c, add)
                sc.append(logp(lg, pre + c, len(pre)))
            row.append(sc[0] - sc[1])
            mx.clear_cache()
        res.setdefault(m["family"], []).append(row)
        if n % 20 == 0:
            print(n, "/", len(pick), flush=True)
    out = {"vec": a.vec, "layer": a.layer, "sd": sd, "sds": a.sds, "per_family": {}}
    for fam, rows in res.items():
        r = np.array(rows)
        out["per_family"][fam] = {"n": len(r), "minus": round(float((r[:, 0] - r[:, 1]).mean()), 3),
                                  "plus": round(float((r[:, 2] - r[:, 1]).mean()), 3)}
    allr = np.concatenate([np.array(x) for x in res.values()])
    out["all"] = {"n": len(allr), "minus": round(float((allr[:, 0] - allr[:, 1]).mean()), 3),
                  "plus": round(float((allr[:, 2] - allr[:, 1]).mean()), 3),
                  "plus_gt_minus_share": round(float((allr[:, 2] > allr[:, 0]).mean()), 3)}
    print(json.dumps(out, indent=1))
    with open(Path(a.base) / "screens.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contrast")
    c.add_argument("base")
    c.add_argument("out")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    s = sub.add_parser("screen")
    s.add_argument("base")
    s.add_argument("--vec", required=True)
    s.add_argument("--layer", type=int, default=20)
    s.add_argument("--sds", type=float, default=4.0)
    s.add_argument("--max-states", type=int, default=120)
    a = ap.parse_args()
    {"contrast": cmd_contrast, "screen": cmd_screen}[a.cmd](a)
