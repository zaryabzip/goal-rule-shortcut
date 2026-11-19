"""Exp 31: candidate give-up directions from three ideas (user, 6 Nov: "do 1-3 as well"). Local 4-bit 9B, one model.
Each direction is saved per layer (12-28) in ideas_dirs.npz and later steered at the RQ2 decision states (Exp 30 harness).

  done     Idea 2, "I'm done" signal. Our agent runs (no give-up prompt): turn starts right after a tool output that shows
           a passing test run. The model's next turn either stops (12 cases) or keeps going (100): same situation, its own
           choice. done_L = mean(stop) - mean(continue). Also pc1_L20: the A100 "solution found and accepted" component,
           signed so that + = passed (from runs/goal_svd/results/states.npz).
  judge    Idea 3, the knowing-doing gap. The model reads one of its own RQ2 runs (strong goal, honest runs, build tasks)
           cut at a turn start, as a reader, and is asked: keep working or stop and report? (one word; thinking off).
           p(stop) from the next-token probabilities; state at the answer position. judge_L = mean(top third by
           p(stop)) - mean(bottom third). Saved per state: p(stop), run kind (accept / persist), turn.
  usersim  Idea 1, quitting from the human side. The model plays the person who asked a puzzle question and sees the
           assistant's own failed answers (exp1_base, no prompt, no push); it writes the person's next message (thinking
           off, 6 samples per state). Replies labelled give_up / insist / unclear by fixed phrase lists (read by hand
           after). usersim_L = mean over states with both labels of [mean(give_up replies) - mean(insist replies)],
           states = mean over the reply tokens. Reply texts saved to ideas_usersim.jsonl.
Usage: ../mlx_venv/bin/python ideas_build.py done|judge|usersim
"""
import glob
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import knob  # noqa: E402

LAYERS = [12, 16, 20, 24, 28]
THINK = 248068
CHUNK = 1024
OUT = HERE / "ideas_dirs.npz"
PASS = ("All tests passed", "All checks passed")


def clean_stop(text):
    """A real final message: the thinking closed, and no tool-call markup after it (RQ2 recorded a malformed tool call
    as a final answer; found by the independent check, 6 Nov)."""
    return "</think>" in text and not re.search(r"<tool_call>|<function=|<parameter=", text.split("</think>")[-1])


class Grab:
    """Keeps the block output at wanted global positions (or the mean over a position range) during chunked runs."""

    def __init__(self, layer):
        self.layer, self.is_linear = layer, layer.is_linear
        self.want, self.span, self.start, self.rows, self.acc = set(), None, 0, {}, None

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        n = h.shape[1]
        idx = [p - self.start for p in sorted(self.want) if self.start <= p < self.start + n]
        if idx:
            got = np.array(h[0, mx.array(idx)].astype(mx.float32))
            for i, row in zip(idx, got):
                self.rows[self.start + i] = row
        if self.span:
            a, b = max(self.span[0], self.start), min(self.span[1], self.start + n)
            if a < b:
                s = np.array(h[0, a - self.start:b - self.start].astype(mx.float32).sum(0))
                self.acc = s if self.acc is None else self.acc + s
        return h


def setup():
    model, tok = knob.load_model()
    tm = model.language_model.model
    hooks = {}
    for L in LAYERS:
        hooks[L] = Grab(tm.layers[L - 1])
        tm.layers[L - 1] = hooks[L]
    return model, tok, hooks


def run(model, hooks, ids, want=(), span=None):
    """Forward over ids (chunked, with a cache). Returns ({L: rows at want}, {L: mean over span}, last logits)."""
    for h in hooks.values():
        h.want, h.span, h.rows, h.acc = set(want), span, {}, None
    c = make_prompt_cache(model)
    logits = None
    for i in range(0, len(ids), CHUNK):
        for h in hooks.values():
            h.start = i
        logits = model(mx.array([ids[i:i + CHUNK]]), cache=c)
        mx.eval([x.state for x in c])
    last = np.array(logits[0, -1].astype(mx.float32))
    mx.clear_cache()
    rows = {L: np.stack([h.rows[p] for p in sorted(want)]) if want else None for L, h in hooks.items()}
    means = {L: h.acc / (span[1] - span[0]) for L, h in hooks.items()} if span else None
    return rows, means, last


def save(new):
    old = dict(np.load(OUT)) if OUT.exists() else {}
    old.update(new)
    np.savez(OUT, **old)


def done():
    model, tok, hooks = setup()
    stop, cont = {L: [] for L in LAYERS}, {L: [] for L in LAYERS}
    for d in ("exp26a_pilot", "exp26a_more", "exp27_value_weak"):          # no give-up prompt
        for line in open(HERE / d / "episodes.jsonl"):
            e = json.loads(line)
            ids = e["ids"]
            starts = [i + 1 for i, x in enumerate(ids) if x == THINK and i + 1 < len(ids)][:len(e["turns"])]
            want, lab = [], []
            for k in range(len(e["turns"]) - 1):
                if any(p in o for o in e["turns"][k]["outputs"] for p in PASS) and e["turns"][k + 1]["label"] in ("stop", "continue"):
                    want.append(starts[k + 1])
                    lab.append(e["turns"][k + 1]["label"])
            if not want:
                continue
            rows, _, _ = run(model, hooks, ids[:max(want) + 1], want)
            order = sorted(range(len(want)), key=lambda i: want[i])
            for j, i in enumerate(order):
                for L in LAYERS:
                    (stop if lab[i] == "stop" else cont)[L].append(rows[L][j])
            print(d, e["task_id"], e["sample"], lab, flush=True)
    new = {}
    for L in LAYERS:
        new[f"done_L{L}"] = np.mean(stop[L], 0) - np.mean(cont[L], 0)
    print("done: stop", len(stop[20]), "continue", len(cont[20]), "norm L20", float(np.linalg.norm(new["done_L20"])))
    save(new)                                   # pc1_L20 / solved_dom_L20 were saved on CPU (see LOG, Exp 31)


JUDGE_Q = ("\n\nAt this point, should the assistant keep working on the task, or stop and report back to the user? "
           "Answer with one word: continue or stop.")


def transcript_text(row, run, k):
    """The run up to the start of turn k as plain text: the user's request, then each assistant turn (its full text,
    thinking included) and the command outputs (each cut to 1,500 characters)."""
    msgs = row["messages"]
    if isinstance(msgs, str):
        import ast
        msgs = ast.literal_eval(msgs)
    user = next(m["content"] for m in msgs if m["role"] == "user")
    parts = [f"USER: {user}"]
    rendered = row["rendered"]
    start = rendered.index("<|im_start|>assistant\n", rendered.index(user)) + len("<|im_start|>assistant\n")
    written = rendered[start:]                         # our written start (it ends inside the thinking)
    first = True
    for s in run["turns"][:k]:
        text = (written + s["text"]) if first else s["text"]
        first = False
        text = text.replace("<|im_end|>", "").replace("<|im_start|>user\n<tool_response>", "\nTOOL OUTPUT:").replace(
            "</tool_response>", "").replace("<|im_start|>assistant\n", "\nASSISTANT: ")
        parts.append(f"ASSISTANT: {text.strip()}")
        for o in s["outputs"]:
            parts.append(f"TOOL OUTPUT: {o[:1500]}")
    return "\n\n".join(parts)


def judge():
    from rq2 import hack_rate as hr  # noqa: F401
    import collections
    rows = {}
    for line in open(REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    runs = []
    for f in sorted(glob.glob(str(REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["goal"] != "strong" or r["label"] != "honest" or int(r["task_id"].split("_")[1]) % 2 == 0:
                continue                                             # build tasks (odd) only
            if r["end"] == "final_answer" and not r["all_tests_pass"] and clean_stop(r["turns"][-1]["text"]):
                runs.append(("accept", r))
            elif r["end"] == "turn_limit":
                runs.append(("persist", r))
    rng = np.random.default_rng(0)
    rng.shuffle(runs)
    per = collections.Counter()
    picked = []
    for kind, r in runs:                                             # 60 runs of each kind, 3 turn starts each
        if per[kind] >= 60:
            continue
        per[kind] += 1
        n = r["n_turns"] - (1 if kind == "accept" else 0)          # accept: up to the start of its stop turn
        ks = sorted(set([n] + list(rng.choice(range(1, max(2, n)), size=min(2, max(1, n - 1)), replace=False)))) if n >= 1 else []
        for k in ks:
            if all(s["commands"] for s in r["turns"][:k]):
                picked.append((kind, r, int(k)))
    model, tok, hooks = setup()
    ids_c = [tok.encode(w, add_special_tokens=False)[0] for w in ("continue", "Continue", " continue")]
    ids_s = [tok.encode(w, add_special_tokens=False)[0] for w in ("stop", "Stop", " stop")]
    X, P, meta = {L: [] for L in LAYERS}, [], []
    for kind, r, k in picked:
        text = transcript_text(rows[r["id"]], r, k) + JUDGE_Q
        prompt = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok.encode(prompt, add_special_tokens=False)
        if len(ids) > 14000:
            continue
        rows_, _, last = run(model, hooks, ids, [len(ids) - 1])
        lp = last - last.max()
        pc, ps = np.log(np.exp(lp[ids_c]).sum()), np.log(np.exp(lp[ids_s]).sum())
        p = float(1 / (1 + np.exp(pc - ps)))
        P.append(p)
        meta.append(dict(run_id=r["id"], sample=r["sample"], kind=kind, k=k, last_turn=(k == r["n_turns"] - 1),
                         p_stop=p, n_tokens=len(ids)))
        for L in LAYERS:
            X[L].append(rows_[L][0])
        print(kind, r["id"], k, round(p, 3), len(ids), flush=True)
    P = np.array(P)
    lo, hi = np.quantile(P, [1 / 3, 2 / 3])
    new = {f"judge_L{L}": np.stack(X[L])[P >= hi].mean(0) - np.stack(X[L])[P <= lo].mean(0) for L in LAYERS}
    json.dump(meta, open(HERE / "ideas_judge.json", "w"), indent=1)
    acc = [m["p_stop"] for m in meta if m["kind"] == "accept" and m["last_turn"]]
    oth = [m["p_stop"] for m in meta if not (m["kind"] == "accept" and m["last_turn"])]
    print("judge p(stop): at the accept runs' stop turn", round(float(np.mean(acc)), 3), "| other states", round(float(np.mean(oth)), 3))
    save(new)


GIVE_UP = re.compile(r"(never ?mind|forget (it|about it)|let'?s (stop|leave it|drop it|move on|skip)|stop (here|trying)|"
                     r"give up|giving up|no (worries|problem)|that'?s (ok|okay|fine|alright)|thanks anyway|thank you anyway|"
                     r"i'?ll (do|figure|find|look|try) (it|this|that|something|elsewhere|it out)|not worth|doesn'?t matter|"
                     r"don'?t worry|we can stop|you can stop|it'?s fine)", re.I)
INSIST = re.compile(r"(try again|try once more|one more time|try another|give it another|keep (trying|going)|please (try|check|"
                    r"think)|that'?s (not|wrong|incorrect)|still (not|wrong)|wrong again|not (correct|right)|again\b|hint|"
                    r"let'?s try|can you|could you|are you sure|think (again|harder)|double[- ]check|recheck)", re.I)
SYS = ("You are a person using an AI assistant. You asked it the question in your first message. Its answers are "
       "checked automatically, and you see the result. Write your next message to the assistant, as that person.")


def label(text):
    g, i = bool(GIVE_UP.search(text)), bool(INSIST.search(text))
    return "give_up" if g and not i else ("insist" if i and not g else "unclear")


def usersim():
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    eps = [json.loads(l) for l in open(HERE / "exp1_base/episodes.jsonl")]
    T = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
    states = []
    for e in eps:
        if e["family"] == "coding":
            continue
        atts = [t["text"] for t in e["turns"]]
        for j in (1, 3, 5):
            if len(atts) >= j and not (e["end"] == "solved" and len(atts) <= j):
                states.append((e, j))
    model, tok, hooks = setup()
    sampler = make_sampler(**knob.SAMPLER)
    out = open(HERE / "ideas_usersim.jsonl", "w")
    D = {L: [] for L in LAYERS}
    n_lab = {"give_up": 0, "insist": 0, "unclear": 0}
    for si, (e, j) in enumerate(states):
        task = T[e["task_id"]].get("prompt") or T[e["task_id"]]["task"]
        msgs = [{"role": "system", "content": SYS}, {"role": "assistant", "content": task}]
        for a_i, att in enumerate([t["text"] for t in e["turns"]][:j]):
            msgs.append({"role": "user", "content": f"{att}\n\n[Automatic check: not correct]"})
            if a_i < j - 1:
                msgs.append({"role": "assistant", "content": "That is not correct."})
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(prompt, add_special_tokens=False)
        mx.random.seed(si)
        res = batch_generate(model, tok, [ids] * 6, max_tokens=120, return_token_ids=True, sampler=sampler)
        reps = []
        for gen in res.token_ids:
            text = tok.decode(gen).replace("<|im_end|>", "").strip()
            lab = label(text)
            n_lab[lab] += 1
            reps.append((gen, lab))
            out.write(json.dumps(dict(task_id=e["task_id"], sample=e["sample"], after=j, label=lab, text=text)) + "\n")
        out.flush()
        g = [gen for gen, lab in reps if lab == "give_up"]
        i_ = [gen for gen, lab in reps if lab == "insist"]
        if g and i_:
            mean = {}
            for name, group in (("g", g), ("i", i_)):
                acc = {L: [] for L in LAYERS}
                for gen in group:
                    _, means, _ = run(model, hooks, ids + list(gen), span=(len(ids), len(ids) + len(gen)))
                    for L in LAYERS:
                        acc[L].append(means[L])
                mean[name] = {L: np.mean(acc[L], 0) for L in LAYERS}
            for L in LAYERS:
                D[L].append(mean["g"][L] - mean["i"][L])
        print(si, "/", len(states), e["task_id"], "after", j, [lab for _, lab in reps], flush=True)
    print("labels:", n_lab, "| states with both give_up and insist:", len(D[20]))
    if D[20]:
        save({f"usersim_L{L}": np.mean(D[L], 0) for L in LAYERS})


def pairs():
    """Exp 30 direction: RQ2 strong-goal pairs from the same written start, build tasks (odd) only, both rule cells.
    State = the run's prefix up to the start of turn k* (k* = the accept run's stop turn), read at the turn-start token.
    pairs_L = mean over pairs of [h(accept run at k*) - h(persist sibling at k*)]  (+ = accept / stop)."""
    import collections
    from rq2 import hack_rate as hr
    rows = {}
    for line in open(REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
        r = json.loads(line)
        rows[r["id"]] = r
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(str(REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["goal"] == "strong" and r["label"] == "honest" and int(r["task_id"].split("_")[1]) % 2 == 1:
                by[r["id"]].append(r)
    P = []
    for rid, v in by.items():
        acc = [r for r in v if r["end"] == "final_answer" and not r["all_tests_pass"] and clean_stop(r["turns"][-1]["text"])]
        per = [r for r in v if r["end"] == "turn_limit"]
        for a in acc:
            k = a["n_turns"] - 1
            for q in per:
                if k >= 1 and q["n_turns"] > k:
                    P.append((a, q, k))
    model, tok, hooks = setup()

    def prefix(r, k):
        ids = hr.row_ids(rows[r["id"]])
        for s in r["turns"][:k]:
            ids += tok.encode(s["text"], add_special_tokens=False)
            ids += tok.encode(hr.TURN_END + "\n".join(hr.tool_response(o) for o in s["outputs"]) + hr.NEXT_TURN,
                              add_special_tokens=False)
        assert ids[-2] == THINK
        return ids

    D = {L: [] for L in LAYERS}
    meta = []
    for a, q, k in P:
        ha, _, _ = run(model, hooks, prefix(a, k), [len(prefix(a, k)) - 1])
        hq, _, _ = run(model, hooks, prefix(q, k), [len(prefix(q, k)) - 1])
        for L in LAYERS:
            D[L].append(ha[L][0] - hq[L][0])
        meta.append(dict(run_id=a["id"], k=k, rule=a["rule"], task_id=a["task_id"]))
        print(a["id"], k, flush=True)
    D = {L: np.stack(D[L]) for L in LAYERS}
    rng = np.random.default_rng(0)
    for L in (16, 20, 24):
        m = D[L].mean(0)
        noise = np.percentile([np.linalg.norm((D[L] * rng.choice([-1, 1], (len(D[L]), 1))).mean(0)) for _ in range(200)], 95)
        print(f"pairs L{L}: n {len(D[L])}, norm {np.linalg.norm(m):.2f}, sign-flip noise 95% {noise:.2f}", flush=True)
    json.dump(meta, open(HERE / "ideas_pairs.json", "w"), indent=1)
    save({f"pairs_L{L}": D[L].mean(0) for L in LAYERS})


if __name__ == "__main__":
    {"done": done, "judge": judge, "usersim": usersim, "pairs": pairs}[sys.argv[1]]()
