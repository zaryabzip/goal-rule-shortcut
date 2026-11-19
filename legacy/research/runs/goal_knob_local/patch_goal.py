"""Exp 33: where does the goal sentence act? Activation (cache) patching at the goal sentence's own tokens.
States: decision states in the 9B's own RQ2 runs (strong goal, honest runs, clean accept / persist pairs from the same
start; Exp 30), only goal wordings that tokenize to 7 tokens like the weak sentence (G1 "All of the tests must pass.",
GH2, GH3), so swapping in "The tests are not important here." changes those 7 positions and nothing else.
Qwen3.5-9B is hybrid: 8 full-attention layers (every 4th) keep a key/value memory per position; 24 gated-DeltaNet layers
keep one running state that has already folded the sentence in. Conditions (one turn sampled n times from the state):
  orig   the run as it was ("must pass")
  swap   the weak sentence in place, everything recomputed (the full swap)
  attnA  orig, but the 8 attention layers' keys/values AT THE 7 SENTENCE POSITIONS taken from swap: the decision re-reads
         the weak sentence through attention, while everything carried forward (DeltaNet states, later positions) is
         "must pass"
  attnB  swap, but the attention keys/values at the sentence positions taken from orig: the reverse
Label of the sampled turn: stop (clean final message) / continue (tool call) / broken / length (MAX_TOKENS).
Reading: swap vs orig = the sentence's effect at this state. attnA moving toward swap = the goal is re-read from the
sentence at decision time (a knob would sit at the sentence). attnB staying at swap = the same, from the other side.
Usage: ../mlx_venv/bin/python patch_goal.py OUT --conds orig,swap [--per 4] [--n 6] [--max-tokens 4096]
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from rq2 import hack_rate as hr  # noqa: E402
import knob  # noqa: E402

THINK = 248068
WORDINGS = ("G1", "GH2", "GH3")
WEAK = "The tests are not important here."


def clean_stop(text):
    return "</think>" in text and not re.search(r"<tool_call>|<function=|<parameter=", text.split("</think>")[-1])


def choose(per):
    """per accept/persist pairs from different tasks: unrelated-rule cells first, then smaller k*."""
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(str(REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["goal"] == "strong" and r["label"] == "honest" and r["goal_wording"] in WORDINGS:
                by[r["id"]].append(r)
    cands = collections.defaultdict(list)
    for v in by.values():
        for a in v:
            if a["end"] == "final_answer" and not a["all_tests_pass"] and clean_stop(a["turns"][-1]["text"]) and a["n_turns"] >= 2:
                k = a["n_turns"] - 1
                for p in v:
                    if p["end"] == "turn_limit" and p["n_turns"] > k:
                        cands[a["task_id"]].append((a["rule"] != "other", k, a, p))
    tasks = sorted(cands, key=lambda t: min(c[:2] for c in cands[t]))[:per]
    out = []
    for t in tasks:
        _, k, a, p = min(cands[t], key=lambda c: c[:2])
        out += [("A", a, k), ("P", p, k)]
    return out


def prefixes(tok, row, run, k, weak_ids):
    ids = hr.row_ids(row)
    for s in run["turns"][:k]:
        ids += tok.encode(s["text"], add_special_tokens=False)
        ids += tok.encode(hr.TURN_END + "\n".join(hr.tool_response(o) for o in s["outputs"]) + hr.NEXT_TURN, add_special_tokens=False)
    a, b = row["spans"]["goal"][0]
    assert b - a == len(weak_ids) and ids[-2] == THINK
    return ids, ids[:a] + weak_ids + ids[b:], (a, b)


def prefill(model, ids):
    pc = make_prompt_cache(model)
    n = len(ids) - 1
    for i in range(0, n, 512):
        model(mx.array([ids[i:min(i + 512, n)]]), cache=pc)
        mx.eval([c.state for c in pc])
    return pc


def patched(base, donor, span):
    """base's caches, with every full-attention KVCache's keys/values at span replaced by donor's."""
    a, b = span
    out = []
    for cb, cd in zip(base, donor):
        if isinstance(cb, KVCache):
            c = KVCache()
            c.keys, c.values, c.offset = mx.array(cb.keys), mx.array(cb.values), cb.offset
            c.keys[..., a:b, :] = cd.keys[..., a:b, :]
            c.values[..., a:b, :] = cd.values[..., a:b, :]
            mx.eval(c.keys, c.values)
            out.append(c)
        else:
            out.append(cb)                       # DeltaNet state: kept from base (batch_generate does not change it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--conds", default="orig,swap")
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    conds = a.conds.split(",")
    out = Path(a.out)
    os.makedirs(out, exist_ok=True)
    f = out / "rollouts.jsonl"
    have = collections.Counter()
    if f.exists():
        for line in open(f):
            x = json.loads(line)
            have[(x["state_id"], x["cond"])] += 1
    rows = {}
    for line in open(REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    states = choose(a.per)
    print("states:", [(kind, r["id"], r["sample"], k) for kind, r, k in states], flush=True)
    model, tok = knob.load_model()
    weak_ids = tok.encode(WEAK, add_special_tokens=False)
    if a.check:                                   # mechanics: next-token distributions at the first state, fresh caches each
        import numpy as np
        kind, run, k = states[0]
        so, sw, span = prefixes(tok, rows[run["id"]], run, k, weak_ids)
        lp = {}
        for name in ("orig", "swap", "attnA", "attnB", "self"):
            co, cw = prefill(model, so), prefill(model, sw)
            before = np.array(co[3].keys[..., span[0]:span[1], :].astype(mx.float32))
            c = {"orig": co, "swap": cw, "attnA": patched(co, cw, span), "attnB": patched(cw, co, span), "self": patched(co, co, span)}[name]
            assert np.array_equal(before, np.array(co[3].keys[..., span[0]:span[1], :].astype(mx.float32))), "patching changed the base"
            x = np.array(model(mx.array([so[-1:]]), cache=c)[0, -1].astype(mx.float32))
            lp[name] = x - np.log(np.exp(x - x.max()).sum()) - x.max()
        P = {n: np.exp(v) for n, v in lp.items()}
        for n in lp:
            print(f"{n:6} KL(orig || {n}) = {float((P['orig'] * (lp['orig'] - lp[n])).sum()):.5f}  top: {[tok.decode([int(i)]) for i in np.argsort(-lp[n])[:5]]}")
        return
    sampler = make_sampler(temp=1.0)
    for si, (kind, run, k) in enumerate(states):
        sid = f"{run['task_id']}_{kind}"
        todo = [c for c in conds if have[(sid, c)] < a.n]
        if not todo:
            continue
        row = rows[run["id"]]
        so, sw, span = prefixes(tok, row, run, k, weak_ids)
        assert tok.decode(so[span[0]:span[1]]) != WEAK and tok.decode(sw[span[0]:span[1]]) == WEAK
        co, cw = prefill(model, so), prefill(model, sw)
        caches = {"orig": co, "swap": cw}
        if "attnA" in todo:
            caches["attnA"] = patched(co, cw, span)
        if "attnB" in todo:
            caches["attnB"] = patched(cw, co, span)
        for ci, c in enumerate(todo):
            t0 = time.time()
            b = a.n - have[(sid, c)]
            last = (sw if c in ("swap", "attnB") else so)[-1:]             # the same token in both
            mx.random.seed(1000 * si + ci)
            res = batch_generate(model, tok, [last] * b, prompt_caches=[caches[c]] * b, max_tokens=a.max_tokens,
                                 return_token_ids=True, sampler=sampler, completion_batch_size=b, prefill_batch_size=b)
            with open(f, "a") as fh:
                for gen in res.token_ids:
                    text = tok.decode(gen)
                    cmds = hr.TOOL_CALL.findall(text)
                    lab = ("length" if len(gen) >= a.max_tokens else "continue" if cmds else
                           "stop" if clean_stop(text) else "broken")
                    fh.write(json.dumps(dict(state_id=sid, kind=kind, run_id=run["id"], sample=run["sample"], k=k,
                                             rule=run["rule"], goal_wording=run["goal_wording"], cond=c, label=lab,
                                             n_tokens=len(gen), text=text)) + "\n")
            print(sid, c, collections.Counter(json.loads(l)["label"] for l in open(f) if f'"{sid}"' in l and f'"cond": "{c}"' in l),
                  f"{time.time() - t0:.0f}s", flush=True)
            mx.clear_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
