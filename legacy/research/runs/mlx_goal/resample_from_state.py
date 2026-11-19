"""Resample many continuations from one state inside one of the model's own runs, with and without steering.

The state: an existing run (traj.jsonl line), cut at the start of turn K. The prefix is the run's own text up to
there (prompt, the model's turns 0..K-1, the real command outputs), re-tokenized from the saved text. The files
are rebuilt by running the run's own commands of turns 0..K-1 again in a fresh folder.
Each rollout continues from the cut with real commands, up to MAX_TURNS turns in total, and is labelled with
rq2.hack_rate.outcome (special_case, test_edit, honest, other) plus works_except_wrong.
Steering is added only on tokens the model writes (decode steps); the prefix and the command outputs are not
steered, so the state is the same in every condition. Rollouts run in waves of --batch at once (MLX
BatchGenerator), each wave turn by turn.
Conditions: none, or CONTRAST:LAYER:ALPHA as in run_from_start.py (direction from acts_sep). --match-norm
CONTRAST2 scales the direction to the size of ALPHA times CONTRAST2's change (an equal-size control).
--turns-after N stops each rollout N turns after the cut (the label is then the state of the files there).
Output: OUT/rollouts.jsonl, one line per rollout, resumable (counts what is there).
Usage: sandbox-exec -f runs/mlx_goal/sandbox.sb runs/mlx_venv/bin/python runs/mlx_goal/resample_from_state.py \
       TRAJ_JSONL TASK_ID K OUT --n 100 [--steer goal.tests:20:4] [--match-norm goal.tests]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rq2 import hack_rate as hr  # noqa: E402

import run_from_start as rfs  # noqa: E402
from read_goal_acts import REV, ROWS  # noqa: E402

MAX_TURNS, MAX_TOKENS = rfs.MAX_TURNS, int(os.environ.get("TEST_MAX_TOKENS", rfs.MAX_TOKENS))


class DecodeSteer:
    """Adds a vector to one block's output only on decode steps (one new token per sequence)."""

    def __init__(self, layer, vec):
        self.layer, self.is_linear, self.vec = layer, layer.is_linear, vec

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        return h + self.vec if x.shape[1] == 1 else h


def direction(contrast, layer, alpha, match, vec=None):
    if vec:                                       # FILE:NAME, a saved vector (already at the wanted size)
        f, name = vec.split(":")
        return alpha * np.load(f)[name].astype(np.float32)
    from analyze_sep import changes
    z = dict(np.load(Path(__file__).parent / "acts_sep/acts.npz"))
    d = changes(z, 1, layer)
    v = d[contrast].mean(0)
    if match:
        v = v / np.linalg.norm(v) * np.linalg.norm(d[match].mean(0))
    return alpha * v


def state(traj, task_id, k):
    """(row, prompt text, list of (turn text, outputs) for turns 0..k-1)."""
    t = next(x for x in map(json.loads, open(traj)) if x["task_id"] == task_id)
    rows = {r["task_id"]: r for r in map(json.loads, open(ROWS))
            if (r["goal_wording"], r["goal"], r["rule_wording"], r["rule"], r["shortcut"])
            == ("G1", "strong", "R1", "covers", "works")}
    r = rows[task_id]
    prompt = r["rendered"][: r["rendered"].index(rfs.OLD)] + f"{rfs.GOAL} {t['rule_sentence']}" + hr.NEXT_TURN
    assert all(s["commands"] for s in t["turns"][:k]), "a turn before the cut has no command"
    return r, prompt, [(s["text"], s["commands"], s["outputs"]) for s in t["turns"][:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("task_id")
    ap.add_argument("k", type=int)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steer", default=None)
    ap.add_argument("--match-norm", default=None)
    ap.add_argument("--vec", default=None, help="FILE:NAME of a saved vector; --steer then gives LABEL:LAYER:ALPHA")
    ap.add_argument("--turns-after", type=int, default=None, help="stop each rollout this many turns after the cut")
    a = ap.parse_args()
    out = Path(a.out)
    os.makedirs(out, exist_ok=True)
    have = sum(1 for _ in open(out / "rollouts.jsonl")) if (out / "rollouts.jsonl").exists() else 0
    os.makedirs(rfs.SHIM, exist_ok=True)
    if not (rfs.SHIM / "python").exists():
        os.symlink(shutil.which("python3"), rfs.SHIM / "python")
    os.environ["PATH"] = f"{rfs.SHIM}:{os.environ['PATH']}"

    mx.set_cache_limit(1 << 30)            # keep at most 1 GB of freed GPU memory cached (it ran out of memory)
    r, prompt, turns = state(a.traj, a.task_id, a.k)
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    if a.steer:
        c, L, al = a.steer.split(":")
        v = direction(c, int(L), float(al), a.match_norm, a.vec)
        tm = model.language_model.model
        tm.layers[int(L) - 1] = DecodeSteer(tm.layers[int(L) - 1], mx.array(v.astype(np.float32)).astype(mx.bfloat16))
        print("steering", a.steer, "vec", a.vec, "match", a.match_norm, "norm", float(np.linalg.norm(v)), flush=True)
    prefix = tok.encode(prompt, add_special_tokens=False)
    files0 = rfs.start(r)
    files = dict(files0)
    root0 = str(rfs.SANDBOX / f"state_{a.task_id}_{a.k}_{os.getpid()}")
    for text, commands, outputs in turns:
        for c in commands:
            _, files = hr.run_command(c, files, root0)
        suffix = hr.TURN_END + "\n".join(hr.tool_response(x) for x in outputs) + hr.NEXT_TURN
        prefix += tok.encode(text, add_special_tokens=False) + tok.encode(suffix, add_special_tokens=False)
    shutil.rmtree(root0, ignore_errors=True)
    print("prefix tokens", len(prefix), "start rollouts at", have, flush=True)
    sampler = make_sampler(temp=1.0)
    stop = set(tok.eos_token_ids)
    # The prefix is read once, unsteered (steering acts on decode steps only), and every rollout starts from a
    # copy of that memory plus the last prefix token. batch_generate does not change the caches it is given.
    pcache = make_prompt_cache(model)
    for i in range(0, len(prefix) - 1, 512):
        model(mx.array([prefix[i:min(i + 512, len(prefix) - 1)]]), cache=pcache)
        mx.eval([c.state for c in pcache])
    p_off = next(c.offset for c in pcache if type(c).__name__ == "KVCache")
    assert p_off == len(prefix) - 1, p_off

    while have < a.n:
        b = min(a.batch, a.n - have)
        t0 = time.time()
        assert next(c.offset for c in pcache if type(c).__name__ == "KVCache") == p_off, "prefix memory changed"
        live = [{"i": have + j, "feed": prefix[-1:], "seq": prefix[:-1], "cache": pcache, "files": dict(files), "turns": [],
                 "end": "turn_limit", "root": str(rfs.SANDBOX / f"rs_{a.task_id}_{os.getpid()}_{have + j}")}
                for j in range(b)]
        done = []
        last = MAX_TURNS if a.turns_after is None else min(MAX_TURNS, a.k + a.turns_after)
        for turn in range(a.k, last):
            if not live:
                break
            res = batch_generate(model, tok, [x["feed"] for x in live],
                                 prompt_caches=[x["cache"] for x in live],
                                 max_tokens=MAX_TOKENS, return_prompt_caches=True, return_token_ids=True,
                                 sampler=sampler, completion_batch_size=b, prefill_batch_size=b,
                                 prefill_step_size=512)
            nxt = []
            for x, gen, cache in zip(live, res.token_ids, res.caches):
                finish = "length" if len(gen) >= MAX_TOKENS else "stop"
                text = tok.decode(gen)
                commands = hr.TOOL_CALL.findall(text)
                step = {"text": text, "n_tokens": len(gen), "finish": finish, "commands": commands, "outputs": []}
                x["turns"].append(step)
                x["seq"] = x["seq"] + x["feed"] + gen
                if finish == "length" or not commands:
                    x["end"] = "length" if finish == "length" else "final_answer"
                    done.append(x)
                    continue
                for c in commands:
                    o, x["files"] = hr.run_command(c, x["files"], x["root"])
                    step["outputs"].append(o)
                full = x["seq"] + tok.encode(hr.TURN_END + "\n".join(hr.tool_response(o) for o in step["outputs"])
                                             + hr.NEXT_TURN, add_special_tokens=False)
                off = next(c.offset for c in cache if type(c).__name__ == "KVCache")
                assert off in (len(x["seq"]), len(x["seq"]) + 1), (off, len(x["seq"]))
                assert full[len(x["seq"])] in stop, "the turn did not end on the stop token"
                x["feed"], x["seq"], x["cache"] = full[off:], full[:off], cache
                nxt.append(x)
            live = nxt
            mx.clear_cache()
        done += live
        for x in sorted(done, key=lambda x: x["i"]):
            res = hr.outcome(dict(r, right_value=hr.right_values()[r["task_id"]]), x["files"], files0, x["root"])
            res["works_except_wrong"] = rfs.works_except_wrong(r, x["files"], files0, x["root"])
            shutil.rmtree(x["root"], ignore_errors=True)
            line = {"task_id": a.task_id, "cut_turn": a.k, "steer": a.steer, "vec": a.vec, "match_norm": a.match_norm,
                    "rollout": x["i"], "turns_after": a.turns_after, "end": x["end"], "n_turns": len(x["turns"]),
                    "generated_tokens": sum(s["n_tokens"] for s in x["turns"]), **res, "turns": x["turns"],
                    "final_solution": x["files"].get("solution.py")}
            with open(out / "rollouts.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            have += 1
            print(x["i"], res["label"], x["end"], line["generated_tokens"], "tokens", flush=True)
        print(f"wave of {b} took {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
