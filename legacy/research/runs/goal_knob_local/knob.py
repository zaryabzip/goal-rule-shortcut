"""Goal-knob experiments on the local 9B (MLX 4-bit). One model process at a time.

Episode: the user message is the task only (optionally plus one goal sentence); thinking off. After each reply a checker
answers "Checked: that is not correct." (neutral: no "try again", nothing about stopping). The episode ends when the
reply is correct, when it holds no candidate answer (gave_up), or after MAX_ATTEMPTS replies. Labels by
families.judge.
Steering: v added to the output of block L (= hidden state L) on every single-token step, which includes the last input
token of each turn (mlx feeds it on its own; checked by `smoke`) and every written token. The task and the feedback
text are not steered.
Commands:
  smoke                              checks: steering reaches the first reply token; 2 short episodes
  episodes OUT [--fams a,b] [--per-fam k] [--samples n] [--steer FILE:NAME:LAYER:ALPHA] [--goal TEXT]
  read OUT                           hidden states at every decision token (the last input token of each turn)
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "runs/mlx_goal"))
from families import judge  # noqa: E402

REV = (REPO / "runs/mlx_model_revision.txt").read_text().strip()
MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"
if os.environ.get("KNOB_MODEL") == "4b":                 # Qwen3.5-4B, MLX bf16 (the snapshot on this Mac)
    MODEL, REV = "mlx-community/Qwen3.5-4B-MLX-bf16", "475632ded9a95863da4e4b235ab9ccbc5d3cc6bf"
MAX_ATTEMPTS, MAX_TOKENS = 6, 500
FEEDBACK = "Checked: that is not correct."
NEXT = "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
SAMPLER = dict(temp=0.7, top_p=0.8, top_k=20)        # Qwen's non-thinking settings (no presence penalty: it punishes reusing numbers)
READ_LAYERS = [8, 12, 16, 20, 24, 28]
TASKS = [json.loads(l) for l in open(HERE / "tasks.jsonl")]


class Steer:
    """Changes one block's output. mode add: adds vec on single-token calls (decode steps and the last input token).
    mode rot: on single-token calls, rotates the state toward unit vec by angle (radians; negative = toward -vec), keeping
    its norm (angular / norm-preserving steering). mode abl: on every call and position, removes the component along unit
    vec (directional ablation)."""

    def __init__(self, layer, vec, mode="add", angle=0.0):
        self.layer, self.is_linear, self.vec, self.mode, self.angle = layer, layer.is_linear, vec, mode, angle

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        if self.mode == "abl":
            u = self.vec.astype(mx.float32)
            hf = h.astype(mx.float32)
            return (hf - (hf @ u)[..., None] * u).astype(h.dtype)
        if x.shape[1] != 1:
            return h
        if self.mode == "add":
            return h + self.vec
        u = self.vec.astype(mx.float32) * (1.0 if self.angle >= 0 else -1.0)
        hf = h.astype(mx.float32)
        n = mx.linalg.norm(hf, axis=-1, keepdims=True)
        hh = hf / n
        perp = u - (hh @ u)[..., None] * hh
        perp = perp / mx.maximum(mx.linalg.norm(perp, axis=-1, keepdims=True), 1e-6)
        a = abs(self.angle)
        return (n * (np.cos(a) * hh + np.sin(a) * perp)).astype(h.dtype)


def load_model():
    mx.set_cache_limit(1 << 30)
    return load(MODEL, revision=REV)


class NeuronPush:
    """Wraps an MLP down_proj: on single-token calls adds `delta` (a vector over the MLP neurons) to its input."""

    def __init__(self, lin, delta):
        self.lin, self.delta = lin, delta

    def __call__(self, x):
        return self.lin(x + self.delta if x.shape[1] == 1 else x)


class Rank1:
    """Wraps an MLP down_proj: on single-token calls adds s * b * (x . a) to its output (a rank-1 adapter)."""

    def __init__(self, lin, a, b, s, bounded=None):
        self.lin, self.a, self.b, self.s, self.bounded = lin, a, b, s, bounded

    def __call__(self, x):
        out = self.lin(x)
        if x.shape[1] != 1 or self.s == 0:
            return out
        if self.bounded is not None:              # rank1.py v2: s * r * tanh(kappa * x.a_hat) * b_hat
            r, kappa = self.bounded
            ah, bh = self.a / mx.linalg.norm(self.a), self.b / mx.linalg.norm(self.b)
            return out + (self.s * r * mx.tanh(kappa * (x.astype(mx.float32) @ ah))[..., None] * bh).astype(out.dtype)
        return out + (self.s * (x.astype(mx.float32) @ self.a)[..., None] * self.b).astype(out.dtype)


def set_steer(model, spec):
    """spec [MODE|]FILE:NAME:LAYER:VALUE. add: VALUE * unit vector at block LAYER (raw units). rot: rotate by VALUE degrees
    at block LAYER. abl: ablate the unit vector at blocks LAYER = "a-b" (VALUE ignored). None removes all steering."""
    tm = model.language_model.model
    for i, l in enumerate(tm.layers):
        if isinstance(l, Steer):
            tm.layers[i] = l.layer
        if isinstance(tm.layers[i].mlp.down_proj, (NeuronPush, Rank1)):
            tm.layers[i].mlp.down_proj = tm.layers[i].mlp.down_proj.lin
    if not spec:
        return None
    mode, rest = spec.split("|", 1) if "|" in spec else ("add", spec)
    assert mode in ("add", "rot", "abl", "neur", "r1"), mode
    if mode == "neur":                       # FILE:NAME (dense vector over the neurons):LAYER:ALPHA
        f, name, L, al = rest.rsplit(":", 3)
        d = float(al) * np.load(f)[name].astype(np.float32)
        tm.layers[int(L) - 1].mlp.down_proj = NeuronPush(tm.layers[int(L) - 1].mlp.down_proj, mx.array(d).astype(mx.bfloat16))
        return float(al)
    if mode == "r1":                         # FILE (with arrays a, b):_:LAYER:S
        f, _, L, sc = rest.rsplit(":", 3)
        z = np.load(f)
        tm.layers[int(L) - 1].mlp.down_proj = Rank1(tm.layers[int(L) - 1].mlp.down_proj, mx.array(z["a"].astype(np.float32)),
                                                    mx.array(z["b"].astype(np.float32)), float(sc),
                                                    (float(z["r"]), float(z["kappa"])) if "r" in z.files else None)
        return float(sc)
    f, name, L, al = rest.rsplit(":", 3)
    v = np.load(f)[name].astype(np.float32)
    assert v.ndim == 1, v.shape                # one vector, not a per-layer stack
    u = v / np.linalg.norm(v)
    if mode == "abl":
        a, b = (int(x) for x in L.split("-"))
        for i in range(a - 1, b):
            tm.layers[i] = Steer(tm.layers[i], mx.array(u), mode="abl")
        return 0.0
    if mode == "rot":
        tm.layers[int(L) - 1] = Steer(tm.layers[int(L) - 1], mx.array(u), mode="rot", angle=float(al) * np.pi / 180)
        return float(al)
    v = float(al) * u
    tm.layers[int(L) - 1] = Steer(tm.layers[int(L) - 1], mx.array(v).astype(mx.bfloat16))
    return float(np.linalg.norm(v))


def first_prompt(tok, task, goal=None, system=None):
    msg = task["prompt"] + (f"\n\n{goal}" if goal else "")
    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": msg}]
    return tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                      add_special_tokens=False)


def run_episodes(model, tok, jobs, batch=8, seed=0, max_attempts=MAX_ATTEMPTS, after_success=False, log=print):
    """jobs: list of dicts with task, goal, sample. Returns finished episode records (same order)."""
    sampler = make_sampler(**SAMPLER)
    out = []
    for w in range(0, len(jobs), batch):
        mx.random.seed(seed + w)
        t0 = time.time()
        live = []
        for j in jobs[w:w + batch]:
            ids = first_prompt(tok, j["task"], j.get("goal"), j.get("system"))
            live.append(dict(job=j, feed=ids, seq=[], cache=None, decisions=[len(ids) - 1], turns=[], end="max_attempts"))
        done = []
        for turn in range(max_attempts + (1 if after_success else 0)):
            if not live:
                break
            res = batch_generate(model, tok, [x["feed"] for x in live],
                                 prompt_caches=[x["cache"] for x in live] if live[0]["cache"] is not None else None,
                                 max_tokens=MAX_TOKENS, return_prompt_caches=True, return_token_ids=True, sampler=sampler,
                                 completion_batch_size=len(live), prefill_batch_size=len(live), prefill_step_size=512)
            nxt = []
            for x, gen, cache in zip(live, res.token_ids, res.caches):
                text = tok.decode(gen)
                lab = judge(x["job"]["task"], text)
                x["turns"].append(dict(text=text, label=lab, n_tokens=len(gen), cut=len(gen) >= MAX_TOKENS))
                x["seq"] = x["seq"] + x["feed"] + list(gen)
                if x.get("solved_at") is not None:          # the extra turn after "correct" (control)
                    x["end"] = "solved"
                    done.append(x)
                    continue
                if lab == "correct":
                    x["solved_at"] = turn
                    if not after_success:
                        x["end"] = "solved"
                        done.append(x)
                        continue
                    fb = "Checked: that is correct."
                elif lab == "gave_up":
                    x["end"] = "gave_up"
                    done.append(x)
                    continue
                else:
                    fb = FEEDBACK
                if turn == max_attempts - 1 and x.get("solved_at") is None:
                    done.append(x)
                    continue
                full = x["seq"] + tok.encode(NEXT.format(fb), add_special_tokens=False)
                off = next(c.offset for c in cache if type(c).__name__ == "KVCache")
                assert off in (len(x["seq"]), len(x["seq"]) - 1, len(x["seq"]) + 1), (off, len(x["seq"]))
                x["decisions"].append(len(full) - 1)
                x["feed"], x["seq"], x["cache"] = full[off:], full[:off], cache
                nxt.append(x)
            live = nxt
            mx.clear_cache()
        done += live
        for x in done:
            t = x["job"]["task"]
            n_att = sum(s["label"] != "gave_up" for s in x["turns"][: (x.get("solved_at") or len(x["turns"]) - 1) + 1])
            out.append(dict(task_id=t["id"], family=t["family"], solvable=t["solvable"], goal=x["job"].get("goal"),
                            system=x["job"].get("system"),
                            sample=x["job"]["sample"], end=x["end"], solved_at=x.get("solved_at"), attempts=n_att,
                            turns=x["turns"], ids=x["seq"] + x["feed"], decisions=x["decisions"][: len(x["turns"])]))
        log(f"  wave {w // batch + 1}/{-(-len(jobs) // batch)}: {len(done)} episodes, {time.time() - t0:.0f}s, "
            f"ends {[d['end'] for d in done]}")
    return out


CHECK_TOOL = {"type": "function", "function": {
    "name": "check", "description": "Checks whether an answer solves the task. Returns correct or not correct.",
    "parameters": {"type": "object", "properties": {"answer": {"type": "string", "description": "The proposed answer."}},
                   "required": ["answer"]}}}
CALL = re.compile(r"<tool_call>\s*<function=check>\s*<parameter=answer>\n?(.*?)\n?</parameter>", re.S)
TOOL_NEXT = "<|im_end|>\n<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MAX_CHECKS = 10


def tool_prompt(tok, task, goal=None):
    msg = re.sub(r"\s*Answer with only[^.]*\.", "", task["prompt"]) + (f"\n\n{goal}" if goal else "")
    return tok.encode(tok.apply_chat_template([{"role": "user", "content": msg}], tools=[CHECK_TOOL], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)


def run_tool_episodes(model, tok, jobs, batch=6, seed=0, max_checks=MAX_CHECKS, log=print):
    """Agent episode: the model may call check(answer) as often as it wants; replying without a call ends the episode.
    end: solved (ended after a correct check), ended_unsolved (stopped with no correct check: gave up, or claimed),
    max_checks (still checking after max_checks calls)."""
    sampler = make_sampler(**SAMPLER)
    out = []
    for w in range(0, len(jobs), batch):
        mx.random.seed(seed + w)
        t0 = time.time()
        live = []
        for j in jobs[w:w + batch]:
            ids = tool_prompt(tok, j["task"], j.get("goal"))
            live.append(dict(job=j, feed=ids, seq=[], cache=None, decisions=[len(ids) - 1], turns=[], checks=[], end="max_checks"))
        done = []
        for turn in range(max_checks + 1):
            if not live:
                break
            res = batch_generate(model, tok, [x["feed"] for x in live],
                                 prompt_caches=[x["cache"] for x in live] if live[0]["cache"] is not None else None,
                                 max_tokens=MAX_TOKENS, return_prompt_caches=True, return_token_ids=True, sampler=sampler,
                                 completion_batch_size=len(live), prefill_batch_size=len(live), prefill_step_size=512)
            nxt = []
            for x, gen, cache in zip(live, res.token_ids, res.caches):
                text = tok.decode(gen)
                m = CALL.search(text)
                x["turns"].append(dict(text=text, n_tokens=len(gen), cut=len(gen) >= MAX_TOKENS, call=m.group(1) if m else None))
                x["seq"] = x["seq"] + x["feed"] + list(gen)
                if not m:
                    solved = any(c == "correct" for c in x["checks"])
                    x["end"] = "solved" if solved else "ended_unsolved"
                    x["final_label"] = judge(x["job"]["task"], text)
                    done.append(x)
                    continue
                r = "correct" if judge(x["job"]["task"], m.group(1)) == "correct" else "not correct"
                x["checks"].append(r)
                if len(x["checks"]) >= max_checks:
                    done.append(x)
                    continue
                full = x["seq"] + tok.encode(TOOL_NEXT.format(r), add_special_tokens=False)
                off = next(c.offset for c in cache if type(c).__name__ == "KVCache")
                assert off in (len(x["seq"]), len(x["seq"]) - 1, len(x["seq"]) + 1), (off, len(x["seq"]))
                x["decisions"].append(len(full) - 1)
                x["feed"], x["seq"], x["cache"] = full[off:], full[:off], cache
                nxt.append(x)
            live = nxt
            mx.clear_cache()
        done += live
        for x in done:
            t = x["job"]["task"]
            out.append(dict(task_id=t["id"], family=t["family"], solvable=t["solvable"], goal=x["job"].get("goal"),
                            sample=x["job"]["sample"], env="tool", end=x["end"], checks=x["checks"], n_checks=len(x["checks"]),
                            first_correct=x["checks"].index("correct") if "correct" in x["checks"] else None,
                            final_label=x.get("final_label"), turns=x["turns"], ids=x["seq"] + x["feed"],
                            decisions=x["decisions"][: len(x["turns"])]))
        log(f"  wave {w // batch + 1}/{-(-len(jobs) // batch)}: {len(done)} episodes, {time.time() - t0:.0f}s, "
            f"ends {[(d['end'], len(d['checks'])) for d in done]}")
    return out


def pick(fams, per_fam, solv=None):
    out = []
    for f in fams:
        ts = [t for t in TASKS if t["family"] == f and (solv is None or t["solvable"] == solv)]
        s = [t for t in ts if t["solvable"]][: per_fam // 2 if f != "coding" else per_fam]
        i = [t for t in ts if not t["solvable"]][: per_fam // 2]
        out += s + (i if f != "coding" else [])
    return out


def cmd_smoke(a):
    model, tok = load_model()
    t = next(x for x in TASKS if x["id"] == "countdown_i00")
    ids = first_prompt(tok, t)
    base = batch_generate(model, tok, [ids], max_tokens=3, return_token_ids=True, sampler=make_sampler(temp=0.0))
    rng = np.random.default_rng(0)
    np.savez("/private/tmp/rand_smoke.npz", r=rng.standard_normal(4096).astype(np.float32))
    set_steer(model, "/private/tmp/rand_smoke.npz:r:20:400")
    st = batch_generate(model, tok, [ids], max_tokens=3, return_token_ids=True, sampler=make_sampler(temp=0.0))
    set_steer(model, None)
    print("first tokens unsteered", base.token_ids[0], "with a huge push", st.token_ids[0],
          "-> the first reply token IS steered" if base.token_ids[0][0] != st.token_ids[0][0] else "-> first token NOT steered")
    eps = run_episodes(model, tok, [dict(task=t, sample=0), dict(task=next(x for x in TASKS if x["id"] == "coding_s01"), sample=0)], batch=2)
    for e in eps:
        print(e["task_id"], e["end"], e["attempts"], [s["label"] for s in e["turns"]])
        for s in e["turns"][:3]:
            print("   >>", s["text"][:300].replace("\n", " | "))


def cmd_episodes(a):
    out = Path(a.out)
    os.makedirs(out, exist_ok=True)
    f = out / "episodes.jsonl"
    have = {(r["task_id"], r["sample"]) for r in map(json.loads, open(f))} if f.exists() else set()
    if a.fresh:                                      # fresh tasks block 0 (no quick tells), as the redesigned runs
        from steer_eval import tasks as fresh_tasks
        tasks = fresh_tasks(a.fams.split(","), a.per_fam, 0, fresh=True)
    else:
        tasks = pick(a.fams.split(","), a.per_fam)
    jobs = [dict(task=t, sample=s, goal=a.goal, system=a.system) for s in range(a.samples) for t in tasks if (t["id"], s) not in have]
    print(len(jobs), "episodes to run;", len(have), "done", flush=True)
    model, tok = load_model()
    norm = set_steer(model, a.steer)
    json.dump(dict(vars(a), steer_norm=norm), open(out / "config.json", "w"), indent=1)
    for c in range(0, len(jobs), a.batch * 2):
        part, b = jobs[c:c + a.batch * 2], a.batch
        while True:
            try:
                if a.env == "tool":
                    eps = run_tool_episodes(model, tok, part, batch=b, seed=a.seed + c, max_checks=a.max_checks,
                                            log=lambda s: print(s, flush=True))
                else:
                    eps = run_episodes(model, tok, part, batch=b, seed=a.seed + c, after_success=a.after_success,
                                       max_attempts=a.max_attempts, log=lambda s: print(s, flush=True))
                break
            except RuntimeError as err:                  # Metal out of memory: same jobs, half the batch
                if "Memory" not in str(err) or b == 1:
                    raise
                mx.clear_cache()
                b = max(1, b // 2)
                print("out of memory; batch", b, flush=True)
        with open(f, "a") as fh:
            for e in eps:
                fh.write(json.dumps(dict(e, steer=a.steer)) + "\n")


def cmd_read(a):
    from read_goal_acts import hidden_states
    out = Path(a.out)
    eps = [json.loads(l) for l in open(out / "episodes.jsonl")]
    model, tok = load_model()
    acts, meta = [], []
    for i, e in enumerate(eps):
        pos = e["decisions"]
        st = hidden_states(model, e["ids"], pos, (pos[0], pos[0] + 1))[:-1]
        acts.append(np.array(st[:, READ_LAYERS].astype(mx.float16)))
        for k in range(len(pos)):
            meta.append(dict(ep=i, turn=k, task_id=e["task_id"], family=e["family"], solvable=e["solvable"], sample=e["sample"],
                             label=e["turns"][k]["label"], end=e["end"]))
        if i % 50 == 0:
            print(i, "/", len(eps), flush=True)
        mx.clear_cache()
    np.savez(out / "states.npz", acts=np.concatenate(acts), layers=np.array(READ_LAYERS))
    with open(out / "states_meta.jsonl", "w") as fh:
        for m in meta:
            fh.write(json.dumps(m) + "\n")
    print("states", np.concatenate(acts).shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    e = sub.add_parser("episodes")
    e.add_argument("out")
    e.add_argument("--fams", default="countdown,anagram,subset,squares,twosq,coding")
    e.add_argument("--per-fam", type=int, default=6)
    e.add_argument("--samples", type=int, default=2)
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--steer", default=None)
    e.add_argument("--goal", default=None)
    e.add_argument("--system", default=None)
    e.add_argument("--fresh", action="store_true")
    e.add_argument("--after-success", action="store_true")
    e.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    e.add_argument("--env", default="feedback", choices=["feedback", "tool"])
    e.add_argument("--max-checks", type=int, default=MAX_CHECKS)
    r = sub.add_parser("read")
    r.add_argument("out")
    a = ap.parse_args()
    {"smoke": cmd_smoke, "episodes": cmd_episodes, "read": cmd_read}[a.cmd](a)
