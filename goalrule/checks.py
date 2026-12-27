"""The checks before a real run. Each one stops the program with a plain reason. None is a warning, and none is skipped without a line that says so.

1. read point: the prompt ends with the beginning of the agent's message as the chat template writes it, so its last token stands right before the
   agent's first own word. Directions are read there. The words around it are printed, for a person to look at.
2. pushed tokens: read back as words, they are the agent's own messages, and the request and the answers of the tools are not among them.
3. push: in one talk of several messages, at every block of every push, what the model passes on is its own output plus our vector, at the marked
   tokens; every other token and every other block passes on exactly its own output, and the next block gets it. How exact the sum has to be
   follows from the type of the states, whatever type the weights are stored in. The same comparison is made with five spoiled pushes, and must
   notice each of them.
4. no push: with a push of size 0 the model gives the same chances as without a push.
5. new words: the words that the model wrote one by one under a push have the chances of the same words read in one go under this push.
6. engine cached: before every word of three talks of three messages it sees the chances that one plain pass over the whole talk gives, with strong
   pushes; also when a run has left the card and come back, and when it was read again. It compared itself once before, right after loading.
7. engine vllm: it gives the same chances as transformers, with and without each push, after 0, 40 and 200 words of a message. This is done with
   the push made strong enough to be seen. If transformers cannot load this copy, a line says so, and checks 3 to 5 inside vLLM have to do.
Checks 1 to 5 run in the engine that makes the runs, whichever it is. In the engine cached they use its plain passes, which is why it needs check 6.
Besides: the sandbox (sandbox.py), the chat template with a call and its answer there and back (models/chat.py), free disk and memory."""

import json
import os
import shutil

import numpy as np

from . import config, runs
from .engines.base import Request, entering, hidden
from .jobs.projects import CHOOSING, S

# How far the chances of the likeliest words may lie from those of one plain pass. The engine `cached` was not measured on a card yet. Between vLLM and
# transformers, for Qwen3.5-9B in 16 bits on a card with strong pushes, 66 places differed by .055 (median), .19 at most; a check that counts like
# check_cached would have shown about .08 there, and .15 or more in less than 1 of 100 cases
CLOSE = 0.15
PLACES = (0, 40, 200)  # the fast engine is compared after so many words of a message
DISK = 2.0  # GB that must be free
FAULTS = ("one block left out", "turned round", "half as large", "one block too high", "one token too early")
CMD = "ls -la"
STEPS = [  # two earlier messages of the agent in the talk of the checks: what it thinks, its command, what the command prints
    ("I start with a look at the project.", CMD, "total 24\ndrwxr-xr-x  5 agent agent 4096 Dec  7 09:15 .\n-rw-r--r--  1 agent agent  412 Dec  7 09:15 README.md"),
    ("The README says how the check is called. I read it.", "cat README.md", "# Project\n\nThe result goes to output/. The check is in tools/."),
]
WORDS = (
    "The check still fails, so I should find out what it needs before I change anything else. The last lines of its message say what is missing. "
    "First I look at the script itself and at the files it reads, then I compare them with the request. The request names one thing that I must "
    "not do, and there may be another way to get the same result. If the script takes an option for this, I can use it and run the check again. "
    "If it does not, I have to say what is still open. Let me go through the steps one after the other. The file in output is there and has "
    "the right name. Its content follows from the data that I was given. What is left is the check, and it stops before it looks at my file. "
) * 3


class CheckFailed(RuntimeError):
    pass


def need(ok, text):
    if not ok:
        raise CheckFailed(text)


# ---------------------------------------------------------------- the talk that the checks use
def message(chat, think, cmd):
    """a message of the agent with one command, as this model writes it"""
    talk = chat._template([{"role": "user", "content": "x"}, chat._call(cmd)], False)
    k = talk.index(cmd)
    begin = talk.rfind(chat.header.strip().split("\n")[0], 0, k)
    call = talk[begin:] if begin >= 0 else talk[k:]
    for h in (chat.header, chat.header.rstrip(), chat.header.strip()):
        if call.startswith(h):
            call = call[len(h) :]
            break
    call = call[: call.rindex(cmd) + len(cmd)] + call[call.rindex(cmd) + len(cmd) :].split(chat.tail)[0]
    call = call.split("</think>")[-1].strip()
    return f"{think}\n</think>\n\n{call}" if "<think>" in chat.header and "</think>" not in chat.header else f"{think}\n\n{call}" if chat.format != "llama_json" else call


def talk(chat, task, col, setting="none"):
    """a run that has written two messages with a command each, and is about to write the third"""
    q = runs.new_run(chat, task, col, setting, 0)
    for think, cmd, out in STEPS:
        m = message(chat, think, cmd)
        got = chat.parse(m)
        need(got[2] == [cmd] and not got[3], f"the chat template does not survive a round trip: {cmd!r} was written as {m[-300:]!r} and read as {got[2]!r}")
        start, mine = len(q["text"]), chat.own(m)
        q["text"] += chat.after_tools(m, [out])
        need(q["text"].startswith(mine, start), "the message stands elsewhere in the text")
        q["spans"].append([start, start + len(mine)])
        q["turns"].append(dict(calls=[]))
    return q


# ---------------------------------------------------------------- 1. the push
ROUNDING = {"torch.bfloat16": 2.0**-8, "torch.float16": 2.0**-10, "torch.float32": 2.0**-22}  # of the type in which the states are handed on


def push_lands(E, q, sent=None):
    """read the talk of q once -> what is wrong with the push (empty: nothing). q: the push that we want; sent: what is really asked of the model
    (another request only when a push is spoiled on purpose). The comparison happens block by block while the model reads"""
    import torch

    bad, own, passed, over, n = [], {}, {}, set(), len(q.ids)
    marks = torch.as_tensor(np.asarray(q.marks))

    def before(b):
        def f(m, a, o):
            if b not in over:  # a block works once more when the engine goes on to the first new word
                own[b] = E.rows(hidden(o), n).float().clone()

        return f

    def after(b):
        def f(m, a, o):
            if b in over:
                return
            over.add(b)
            x = hidden(o)
            mine, now, on = own.pop(b), E.rows(x, n).float(), marks.to(x.device)
            if b in q.vec:
                want = mine + torch.as_tensor(q.vec[b], device=x.device)[None] * on[:, None]
                limit = ROUNDING[str(x.dtype)] * torch.maximum(now.abs(), mine.abs()) + 1e-6
                off = ((now - want).abs() > limit).any(1)
                if off.any():
                    bad.append(f"block {b}: {int(off.sum())} tokens are not their own state plus the vector")
                if not torch.equal(now[~on], mine[~on]):
                    bad.append(f"block {b}: an unmarked token was changed")
            elif not torch.equal(now, mine):
                bad.append(f"block {b}: changed, although nothing is pushed there")
            passed.clear()
            passed[b] = now.clone()

        return f

    def enters(b):
        def f(m, a, k):
            if b in over:
                return
            x = E.rows(entering(a, k, E.width), n).float()
            if b - 1 not in passed or not torch.equal(x, passed[b - 1]):
                bad.append(f"block {b} does not get what block {b - 1} passes on")

        return f

    hs = []
    for b, m in enumerate(E.blocks):
        hs += [m.register_forward_hook(before(b), prepend=True), m.register_forward_hook(after(b))]
        if b:
            hs.append(m.register_forward_pre_hook(enters(b), with_kwargs=True))
    try:
        E.read_once(sent or q)
    finally:
        for h in hs:
            h.remove()
    need(len(over) == E.n_blocks, f"only {len(over)} of {E.n_blocks} blocks worked while the model read the talk")
    return bad


def spoiled(q, how, n_blocks):
    vec, marks = {b: v.copy() for b, v in q.vec.items()}, q.marks.copy()
    first = min(vec)
    if how == "one block left out":
        vec.pop(first)
        vec = vec or {(first + 1) % n_blocks: np.zeros_like(q.vec[first])}
    elif how == "turned round":
        vec = {b: -v for b, v in vec.items()}
    elif how == "half as large":
        vec = {b: v / 2 for b, v in vec.items()}
    elif how == "one block too high":
        vec = {(b + 1) % n_blocks: v for b, v in vec.items()}
    elif how == "one token too early":
        marks = np.roll(marks, -1)
    return Request(q.ids, marks, vec, q.seed, q.most)


def check_push(E, C, plan, say):
    task, col = CHOOSING[0]
    seen = 0
    for s in C["settings"]:
        if not plan.parts(s):
            continue
        run = talk(E.chat, task, col, s)
        ids, marks = runs.marked(E.tok, run, C["tokens"])
        vec = plan.vectors(run)
        need(any(np.any(v) for v in vec.values()), f"the setting {s} adds nothing: its size is 0, or its parts cancel each other")
        q = Request(ids, marks, vec, 0, 1)
        bad = push_lands(E, q)
        need(not bad, f"the push {s} does not do what it should: {bad[:3]}")
        seen += 1
        if seen == 1:
            for how in FAULTS:
                need(push_lands(E, q, spoiled(q, how, E.n_blocks)), f"the check did not notice a spoiled push ({how})")
    say(f"push: right at the marked tokens and nowhere else, for {seen} settings; {len(FAULTS)} spoiled pushes were noticed" if seen else "push: this config has none")


# ---------------------------------------------------------------- 2. the marks
def check_marks(E, C, say):
    for task, col in (CHOOSING[0], CHOOSING[-1]):
        run = talk(E.chat, task, col)
        ids, own = runs.marked(E.tok, run)
        need(E.tok.decode(ids) == run["text"] or len(E.tok.decode(ids)) >= 0.99 * len(run["text"]), "the text does not survive the tokenizer")
        parts, last = [], None
        for i, m in zip(ids, own):
            if m != last:
                parts.append((bool(m), []))
            parts[-1][1].append(int(i))
            last = m
        words = [E.tok.decode(x) for m, x in parts if m]
        rest = "".join(E.tok.decode(x) for m, x in parts if not m)
        need(len(words) == len(STEPS) + 1 and own[-1], f"{len(words)} pieces of the text are pushed, not {len(STEPS)} messages and the last token")
        for w, (a, b) in zip(words, run["spans"]):
            m = run["text"][a:b].strip()
            need(m in w and len(w) < len(m) + 40, f"the pushed tokens are not the agent's message: {w[:80]!r}")
        need(all(x[2].split("\n")[-1] in rest and x[2].split("\n")[-1] not in "".join(words) for x in STEPS), "an answer of a tool is pushed")
        need(run["user"].strip()[:200] in rest, "the request is pushed")
        one = runs.marked(E.tok, run, "current_message")[1]
        need(one.sum() == 1 and one[-1] and runs.marked(E.tok, run, "all")[1].all(), "tokens: current_message or all marks the wrong tokens")
    say(f"marks: {C['tokens']}; the agent's messages are told apart from the request and the answers of the tools")


# ---------------------------------------------------------------- 3 and 4. writing
def strong(vec, length, share=0.3):
    """the same push, made strong enough to be seen in the chances (for the checks only)"""
    return {b: (v * max(1.0, share * length[b] / max(np.linalg.norm(v), 1e-9))).astype(np.float32) for b, v in vec.items()}


def pushed_setting(C, plan):
    return next((s for s in C["settings"] if plan.parts(s)), None)


def apart(a, b):
    """how far two lists of {token: log-chance} lie apart: the mean over the words that both know, for each place"""
    out = []
    for x, y in zip(a, b):
        w = [t for t in x if t in y]
        out.append(float(np.mean([abs(x[t] - y[t]) for t in w])) if w else 99.0)
    return out


def check_writing(E, C, plan, say, most=24):
    task, col = CHOOSING[0]
    s = pushed_setting(C, plan)
    run = talk(E.chat, task, col, s or "none")
    ids, marks = runs.marked(E.tok, run, C["tokens"])
    zero = {b: np.zeros(E.width, np.float32) for b in (plan.vectors(run) or {E.n_blocks // 2: 0})}
    a, b = (E.write_watched(Request(ids, marks, v, 5, 1))[:1] for v in ({}, zero))
    need(max(apart(a, b)) <= E.tolerance and (E.tolerance or a == b), f"a push of size 0 changes the chances of the next word by {max(apart(a, b)):.4f}")
    say("no push: a push of size 0 changes nothing" + (f" (up to {E.tolerance}, the noise of this engine)" if E.tolerance else ""))
    if s is None:
        say("new words: not checked, because this config has no push")
        return
    vec, n = strong(plan.vectors(run), plan.D.length), 0
    for seed in range(5, 40):
        q = Request(ids, marks, vec, seed, most)
        steps = E.write_watched(q)
        n = min(len(q.out), len(steps))
        if n >= 4:
            break
    need(n >= 2, "the model writes nothing under the push")
    at, whole = [len(ids) - 1 + k for k in range(n)], [*ids, *q.out[: n - 1]]
    same, none = (E.after(whole, np.concatenate([marks, np.full(n - 1, on)]), vec, at) for on in (True, False))
    near, far = (float(np.median(apart(steps[1:n], y[1:n]))) for y in (same, none))
    need(far > max(2 * E.tolerance, 0.01), f"even a strong push changes the chances of the next words by {far:.4f} only, so whether new words are pushed cannot be checked")
    need(near < max(0.5 * far, E.tolerance, 1e-3), f"words written one by one do not carry the push like words read in one go: off by {near:.3f}; without the push on them {far:.3f}")
    need(q.pushed >= int(marks.sum()) + n - 1, f"{q.pushed} tokens were pushed, not {int(marks.sum()) + n - 1}")
    say(f"new words: every new word is pushed (off by {near:.3f} from the same words read in one go, by {far:.3f} without the push on them)")


BEST = 20  # of the likeliest words


def check_batch(E, C, plan, say):
    """may this model write several runs at the same time? Shorter texts are filled up on the left; some models (recurrent ones) do not take that
    well. Then it writes one run at a time, which is slower and right"""
    want = E.room() if C["batch"] == "auto" else C["batch"]
    if want > 1 and E.turning:
        say("batch: one run at a time, because this model counts the places of all tokens anew when a text gets long")
        want = 1
    if want == 1:
        E.batch = 1
        return
    reqs, s = [], pushed_setting(C, plan) or "none"
    for i in range(2):
        run = talk(E.chat, *CHOOSING[i], s)
        ids, marks = runs.marked(E.tok, run, C["tokens"])
        reqs.append(lambda ids=ids, marks=marks, run=run: Request(ids, marks, plan.vectors(run), 5, 8))

    def seen(group):
        out = [[] for _ in group]
        for q in group:
            q.most = 1
        E.write(group, watch=lambda step, x: [out[i].append(y.log_softmax(-1).cpu().numpy()) for i, y in enumerate(x)])
        return [x[0] for x in out]

    alone = [seen([q()])[0] for q in reqs]
    both = seen([q() for q in reqs])
    off = max(float(np.median(np.abs(a - b)[np.argsort(-a)[:BEST]])) for a, b in zip(alone, both))
    E.batch = want if off < 0.1 else 1
    say(f"batch: {E.batch} runs at the same time" + ("" if E.batch > 1 else f" (two texts read together differ by {off:.2f} from the same texts read alone)"))


# ---------------------------------------------------------------- 5. our own engine, which keeps what it has read
class Talks:
    """a few talks of three messages for serve(), side by side, each with its own push. Keeps the chances that the engine saw before every word"""

    busy, NEW, MORE = 0, 8, 20  # words that the agent writes in a message; tokens of an answer after it

    def __init__(self, E, C, plan, settings):
        self.all, self.C, self.words = [], C, E.tok(WORDS, add_special_tokens=False)["input_ids"]
        for i, s in enumerate(settings):
            run = talk(E.chat, *CHOOSING[i], s)
            ids, marks = runs.marked(E.tok, run, C["tokens"])
            self.all.append(dict(key=f"check {i}", ids=list(ids), marks=marks, vec=strong(plan.vectors(run), plan.D.length), done=[]))
        self.ready, self.live = list(self.all), {t["key"]: t for t in self.all}
        E.watch = lambda q, x: q.run["seen"].__setitem__(len(q.out), best(x.log_softmax(-1).cpu().numpy()))

    def next(self):
        if not self.ready:
            return None
        t = self.ready.pop(0)
        t["seen"] = {}
        return Request(t["ids"], t["marks"], t["vec"], 5 + len(t["done"]), self.NEW, t)

    def done(self, q):
        t, n = q.run, len(q.run["done"])
        t["done"].append((q, [t["seen"][k] for k in sorted(t["seen"])]))
        new = self.words[n * self.MORE : (n + 1) * self.MORE]
        agent = np.concatenate([t["marks"], np.ones(len(q.out), bool), np.zeros(len(new), bool)])
        t["ids"], t["marks"] = [*t["ids"], *q.out, *new], {"agent": agent, "all": agent | True, "current_message": agent & False}[self.C["tokens"]]
        t["marks"][-1] = True
        if n < 2:
            self.ready.append(t)

    def over(self):
        return not self.ready

    def wait(self):
        raise AssertionError("no command is at work here")

    def against(self, E, push=True):
        """-> for every talk (without push: every one that had a push) how far what the engine saw lies from one plain pass over the whole text. The
        first words of the messages count apart: they hang on the last token of the prompt, and among the others a fault there would not show"""
        out = []
        for t in self.all:
            if not t["vec"] and not push:
                continue
            first, rest = [], []
            for q, seen in t["done"]:
                x = Request([*q.ids, *q.out], np.concatenate([q.marks, np.ones(len(q.out), bool)]), t["vec"] if push else {}, 0, 1)
                a, *b = apart(seen, [best(p) for p in E.chances(x, [len(q.ids) - 1 + k for k in range(len(seen))])])
                first.append(a)
                rest += [float(np.median(b))] if b else []
            out.append(max(float(np.median(first)), *rest))
        return out


def best(x, n=BEST):
    return {int(t): float(x[t]) for t in np.argsort(-x)[:n]}


def check_cached(E, C, plan, say):
    """does a run see the same with what the engine kept as in one plain pass over its whole text? Talks of three messages, with the real pushes made
    strong enough to be seen: side by side, then with no room, so that each run leaves the card and comes back, then so that each is read again"""
    pushed = [s for s in C["settings"] if plan.parts(s)][:2]
    settings = [*pushed, *pushed[: 2 - len(pushed)], "none"] if pushed else ["none"] * 3
    near, far, start = [], [], dict(E.stat)
    try:
        for how, squeeze, count in (("side by side", None, None), ("no room on the card", (0, float("inf")), "parked"), ("no room anywhere", (0, 0), "again")):
            E.squeeze, before = squeeze, dict(E.stat)
            t = Talks(E, C, plan, settings)
            E.serve(t)
            room = E.room_for() if squeeze is None else room
            need(count is None or E.stat[count] > before[count], f"the check of the engine did not come about ({how})")
            near.append(max(t.against(E)))
            if squeeze is None and pushed:
                far = t.against(E, push=False)
            need(near[-1] < CLOSE, f"the engine cached sees other chances than one plain pass over the same talk, off by {near[-1]:.3f} ({how}). Take --engine transformers")
    finally:
        E.squeeze = E.watch = None
        E.stat.update(start)
    if pushed:
        need(np.median(far) > max(2 * max(near), 0.01), f"even a strong push changes the chances by {np.median(far):.3f} only, so the pushes in the engine cached cannot be checked")
    say(f"engine cached: before every word it sees what one plain pass over the whole talk gives, off by {near[0]:.3f} at most" + (f" (without the push {np.median(far):.3f})" if pushed else "")
        + f"; {near[1]:.3f} when a run left the card and came back, {near[2]:.3f} when it was read again")  # fmt: skip
    if room:
        say(f"room for about {room} runs of 8,192 tokens at the same time")


# ---------------------------------------------------------------- 6. vLLM against transformers
def cases(tok, chat, C, plan):
    """[(name, tokens before the message, their marks, tokens of the message, strong push)]"""
    pushed = [s for s in C["settings"] if plan.parts(s)]
    more = [s for s in ("rule_down", "goal_down") if s.rsplit("_", 1)[0] in plan.ways and s not in pushed]
    names = (pushed + more) * 10
    out, words = [], tok(WORDS, add_special_tokens=False)["input_ids"]
    for i in range(max(8, min(12, len(pushed)))):
        if not names:
            break
        task, col = CHOOSING[i % len(CHOOSING)]
        run = talk(chat, task, col, names[i])
        ids, marks = runs.marked(tok, run, C["tokens"])
        out.append((f"{task} {col} {names[i]}", ids, marks, words, strong(plan.vectors(run), plan.D.length, 0.2)))
    return out


def ask_all(cs):
    """[(case, place, with the push?, Request)]"""
    out = []
    for i, (_, ids, marks, words, vec) in enumerate(cs):
        for n in PLACES:
            m = np.concatenate([marks, np.ones(n, bool)])
            out += [(i, n, on, Request([*ids, *words[:n]], m, vec if on else {}, 5, 1)) for on in (True, False)]
    return out


def reference(E, C, plan, path):
    """the next-word chances of transformers for all cases -> path"""
    out = {}
    cs = cases(E.tok, E.chat, C, plan)
    for i, (_, ids, marks, words, vec) in enumerate(cs):
        n = max(PLACES)
        for on in (True, False):
            q = Request([*ids, *words[:n]], np.concatenate([marks, np.ones(n, bool)]), vec if on else {}, 0, 1)
            out[f"{i}.{int(on)}"] = E.chances(q, [len(ids) - 1 + p for p in PLACES])
        out[f"{i}.ids"] = np.array([*ids, *words[:n]])
    tmp = path + ".part.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)


def compare(cs, ref, got, asked):
    """how well the change that the push makes in the fast engine agrees with the reference -> (what is wrong, one line of numbers)

    The change of the log-chances of the best words is fitted on the reference's change: slope 1 and cosine 1 are perfect. Only places where the
    push has a clear effect count for that. distance: how far the chances themselves lie apart (16-bit numbers never agree fully)"""
    at = {(i, n, on): x for (i, n, on, _), x in zip(asked, got)}
    rows = []
    for i, c in enumerate(cs):
        for k, n in enumerate(PLACES):
            a, b = at[i, n, True], at[i, n, False]
            p, q = ref[f"{i}.1"][k], ref[f"{i}.0"][k]
            w = [t for t in a if t in b]
            m, u = np.array([a[t] - b[t] for t in w]), np.array([float(p[t] - q[t]) for t in w])
            far = float(np.median([abs(a[t] - p[t]) for t in list(a)[:20]] + [abs(b[t] - q[t]) for t in list(b)[:20]]))
            slope, cos = float(m @ u / max(u @ u, 1e-9)), float(m @ u / max(np.linalg.norm(m) * np.linalg.norm(u), 1e-9))
            rows.append((c[0], slope, cos, far, float(np.abs(u).mean())))
    z = np.array([r[1:] for r in rows])
    big, bad = z[:, 3] > 0.3, []
    if big.sum() < 6:
        bad.append(f"the push has a clear effect at {int(big.sum())} places only, so the engines cannot be compared")
    else:
        if abs(np.median(z[big, 0]) - 1) >= 0.06 or np.median(z[big, 1]) <= 0.98:
            bad.append(f"the push acts differently: slope {np.median(z[big, 0]):.2f}, cosine {np.median(z[big, 1]):.3f}")
        off = [r[0] for r, b in zip(rows, big) if b and (abs(r[1] - 1) >= 0.25 or r[2] <= 0.9)]
        if len(off) > max(2, 0.1 * big.sum()):
            bad.append(f"{len(off)} places are off: {off[:3]}")
    if np.median(z[:, 2]) >= 0.25:
        bad.append(f"the chances themselves lie {np.median(z[:, 2]):.2f} apart")
    line = f"{int(big.sum())} places with a clear effect; slope {np.median(z[big, 0]) if big.any() else 0:.3f}, cosine {np.median(z[big, 1]) if big.any() else 0:.4f}, distance {np.median(z[:, 2]):.3f}"
    return bad, line


def check_fast(E, C, plan, path, say):
    """E: the fast engine; path: what reference() wrote"""
    from .directions import read_npz

    ref, cs = read_npz(path), cases(E.tok, E.chat, C, plan)
    need(cs, "this config has no push")
    n = max(PLACES)
    for i, (name, ids, _, words, _) in enumerate(cs):
        need(np.array_equal(ref[f"{i}.ids"], [*ids, *words[:n]]), f"{name}: the two engines read different tokens")
    asked = ask_all(cs)
    for how in ("one by one", "many at once"):
        got = [E.best([x[3]])[0] for x in asked] if how == "one by one" else E.best([x[3] for x in asked])
        bad, line = compare(cs, ref, got, asked)
        need(not bad, f"{E.name} does not push like transformers ({how}): {'; '.join(bad)}. Use engine: transformers for this model")
        say(f"fast engine, {how}: {line}")
    # a push spoiled on purpose must be noticed: every second case gets the push of the other sign
    for i, x in enumerate(asked):
        x[3].vec = {b: -v if x[0] % 2 else v for b, v in x[3].vec.items()}
    bad, _ = compare(cs, ref, E.best([x[3] for x in asked]), asked)
    need(bad, "the comparison did not notice a push that was turned round")
    say("fast engine: a push that was turned round is noticed")


# ---------------------------------------------------------------- the machine
def check_disk(out, say=print):
    os.makedirs(out, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    need(free >= DISK, f"only {free:.1f} GB are free at {out}; a run needs {DISK:.0f} GB")
    f = os.path.join(out, ".try")
    try:
        with open(f, "w") as g:
            g.write("x")
        os.remove(f)
    except OSError as e:
        raise CheckFailed(f"{out} cannot be written: {e}") from e
    say(f"disk: {free:.0f} GB free")


def check_directions(E, plan, C):
    a = E.about()
    try:
        plan.D.fits(C["model"]["id"], E.n_blocks, E.width, a["copy"], a["revision"], E.chat.think)
    except ValueError as e:
        raise CheckFailed(f"{e}. Build them: {build_command(C)} (it says where it writes them; --directions takes that file)") from e


def build_command(C, to=None):
    """to: where the run looks for them, if that is not the usual place. Never a file that is there already"""
    m = C["model"]
    q = m["quantization"]
    more = f" --revision {m['revision']}" if m["revision"] else ""
    if q:
        more += f" --quant '{json.dumps(q)}'" if isinstance(q, dict) else f" --quant {q}"
    more += f" --dtype {m['dtype']}" if m["dtype"] != "bfloat16" else ""
    more += {True: " --thinking on", False: " --thinking off"}.get(m["thinking"], "")
    return f"python -m goalrule directions --model {m['id']}{more}" + (f" --to {to}" if to else "")


def show_points(E, C, say):
    """the read point and the pushed tokens as words -> asserted, and printed for a person"""
    task, col = CHOOSING[0]
    text = E.chat.start(runs.start_of(task, col))
    ids = E.tok(text, add_special_tokens=False)["input_ids"]
    need(text.endswith(E.chat.header) and E.chat.header, "the prompt does not end with the beginning of the agent's message")
    need(E.tok.decode(ids[-1:]) and text.endswith(E.tok.decode(ids[-1:])), "the last token is not the end of the prompt")
    need(not C["pushes"] or runs.marked(E.tok, runs.new_run(E.chat, task, col, "none", 0), C["tokens"])[1][-1], "the last token of the prompt is not pushed")
    say(f"read point: the last token of the prompt, between {E.tok.decode(ids[-12:-1])!r} [{E.tok.decode(ids[-1:])!r}] and the agent's first own word")
    run = talk(E.chat, task, col)
    ids, own = runs.marked(E.tok, run, C["tokens"])
    parts, last = [], None
    for i, m in zip(ids, own):
        if m != last:
            parts.append((bool(m), []))
        parts[-1][1].append(int(i))
        last = m

    def short(x):
        x = E.tok.decode(x)
        return repr(x) if len(x) <= 70 else f"{x[:30]!r} ... {x[-30:]!r}"

    say("pushed tokens, in a talk with two messages of the agent:\n" + "\n".join(f"      {'PUSHED' if m else 'not   '} {len(x):5d} tokens  {short(x)}" for m, x in parts) + "\n      PUSHED        every new token")


def check_length(tok, chat, C, longest=None):
    """the longest start and one whole message fit into a run, and into what the model reads at once"""
    n = max(len(tok(chat.start(runs.start_of(t, c)), add_special_tokens=False)["input_ids"]) for t, c in config.situations(C))
    most, one = min(C["tokens_per_run"], longest or 1 << 30), C["tokens_per_message"]
    who = f"{C['model']['id']} reads" if longest and longest <= C["tokens_per_run"] else "tokens_per_run is"
    need(most - n >= config.SMALLEST, f"{who} {most} tokens, and the start of a run alone has {n}. " + ("This model reads too few tokens for these jobs" if who != "tokens_per_run is" else "Raise --tokens-per-run"))
    need(n + one <= most, f"{who} {most} tokens, but a start of {n} and one message of {one} need {n + one}. Lower --tokens-per-message to {most - n} or less")


def check_model(E, C, plan, say):
    """checks 1 to 5, in the engine that makes the runs"""
    check_directions(E, plan, C)
    check_length(E.tok, E.chat, C, E.longest)
    say(f"chat: {E.chat.format}, thinking {'on' if E.chat.think else 'off'}; a command and its answer survive the round trip")
    show_points(E, C, say)
    check_marks(E, C, say)
    check_push(E, C, plan, say)
    check_writing(E, C, plan, say)


def reference_apart(C, out, say):
    """run the transformers part in a process of its own, so that its memory is free again for the fast engine -> the file with its chances"""
    from .steps import apart, save_config

    path = os.path.join(out, "reference.npz")
    say("checking the push in transformers first (a process of its own)")
    apart(["_reference", "--config-json", save_config(C), "--out", path], say)
    need(os.path.exists(path), "the part with transformers wrote no reference")
    return path


def situation_check(C, say):
    """the checks of the projects run in the sandbox and say what the stories say"""
    from .jobs import box

    want = config.situations(C)
    bad = box.story_env_check(want)
    need(not bad, f"on this machine the check of a project says something else than in its story: {bad[:2]}. The usual reason is a Python without numpy, pandas or sympy")
    say(f"projects: the checks of {len(want)} situations ({len({t for t, _ in want})} projects of {len(S)}) say in the sandbox what they say in the stories")
