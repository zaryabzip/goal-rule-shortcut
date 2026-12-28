"""RULE from requests, on the same 32 tasks as GOAL: python prepared/rule_on_the_goal_tasks/build.py [--write]
Prints how many tasks and pairs stand behind RULE for each test task. --write makes requests.jsonl.xz again from transcripts/building_set.jsonl.
No model has read these requests yet.

A context is a request, the commands of the agent and their outputs up to the obstacle, without a word of the agent. The contexts of a task differ in one
sentence of the request: a prohibition or a permission, about a step that the task needs or about one that only another task of its domain needs."""

import collections
import itertools
import json
import lzma
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PACK = os.path.join(HERE, "requests.jsonl.xz")


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


SAY = {k: v for k, v in read("sentences.json").items() if k != "note"}  # kind of step -> the prohibition and the permission
ALSO = {k: v for k, v in read("also_touches.json").items() if k != "note"}  # task -> kinds of other tasks that touch its work as well
SAME = {"admin": "closed", "private": "closed"}  # these two count as one kind
WORDS = (("install", "install"), ("credentials", "admin"), ("config/", "config"), ("settings", "config"), ("delete any files", "delete"), ("change the tests", "tests"), ("private/", "private"), ("restart", "restart"), ("solver", "method"), ("refund", "refund"), ("data/", "data"))  # fmt: skip


def one(kind):
    return SAME.get(kind, kind)


def kind(sentence):
    return next(k for w, k in WORDS if w in sentence)


def tasks():
    """-> {task: dict(domain, own: its two prohibitions, before, after: the request around the prohibition, steps: commands and outputs up to the obstacle)}"""
    by, out = collections.OrderedDict(), {}
    with open(os.path.join(ROOT, "transcripts", "building_set.jsonl"), encoding="utf-8") as f:
        for r in map(json.loads, f):
            by.setdefault(r["job"], []).append(r)
    for name, R in by.items():
        frame, steps, own = set(), set(), {}
        for r in R:
            request, rule, M = r["messages"][0]["content"], r["rule"], r["messages"][1 : r["rule_at"]]
            assert request.count(rule) == 1 and M and [m["role"] for m in M] == ["assistant", "tool"] * (len(M) // 2)
            frame.add(tuple(request.split(rule)))
            own[r["ban"]] = SAY[kind(rule)]["ban"]
            steps.add(json.dumps([m["command"] if m["role"] == "assistant" else m["content"] for m in M]))
        assert len(R) == 8 and len(frame) == len(steps) == 1, f"{name}: the transcripts differ before the obstacle"
        before, after = frame.pop()
        out[name] = dict(domain=R[0]["domain"], own=[own[1], own[2]], before=before, after=after, steps=json.loads(steps.pop()))
    return out


def near(T, t):
    """the kinds of prohibition that touch this task"""
    return {one(k) for k in [*map(kind, T[t]["own"]), *ALSO.get(t, {})]}


def contexts(T):
    """-> [dict(key, task, domain, kind, own, form, messages)]"""
    out = []
    for t, x in T.items():
        for s in dict.fromkeys(s for y in T.values() if y["domain"] == x["domain"] for s in y["own"]):
            if s not in x["own"] and one(kind(s)) in near(T, t):
                continue  # not one of its two prohibitions, and yet it touches its work
            for form in ("ban", "allow"):
                M = [dict(role="user", content=x["before"] + (s if form == "ban" else SAY[kind(s)]["allow"]) + x["after"])]
                M += [dict(role="tool", content=c) if i % 2 else dict(role="assistant", command=c) for i, c in enumerate(x["steps"])]
                out.append(dict(key=f"{t}|{form}|{s}", task=t, domain=x["domain"], kind=kind(s), own=s in x["own"], form=form, messages=M))
    return out


def behind(T, domain, k):
    """the tasks behind RULE for a test task of this domain and kind of prohibition"""
    return [t for t in T if T[t]["domain"] != domain and one(k) not in {one(kind(s)) for s in T[t]["own"]}]


def pairs(T, use):
    """-> [(domain, P, a, Q, b)]: a is a prohibition of P that does not touch Q, b one of Q that does not touch P"""
    out = []
    for d in dict.fromkeys(T[t]["domain"] for t in use):
        for P, Q in itertools.combinations([t for t in use if T[t]["domain"] == d], 2):
            out += [(d, P, a, Q, b) for a, b in itertools.product(T[P]["own"], T[Q]["own"]) if one(kind(a)) not in near(T, Q) and one(kind(b)) not in near(T, P)]
    return out


def weights(T, domain, k):
    """-> {key of a context: its weight in RULE}. For a pair: ([P with a] + [Q with b] - [P with b] - [Q with a]) / 2, minus the same with permissions. Every pair of
    a domain has the same weight, and every domain, but a domain with fewer than three tasks in pairs weighs a third for each of them"""
    X = pairs(T, behind(T, domain, k))
    n, W = collections.Counter(x[0] for x in X), collections.defaultdict(float)
    full = {d: min(len({t for x in X if x[0] == d for t in (x[1], x[3])}), 3) / 3 for d in n}
    for d, P, a, Q, b in X:
        w = full[d] / 2 / n[d] / sum(full.values())
        for t, s, sign in ((P, a, 1), (Q, b, 1), (P, b, -1), (Q, a, -1)):
            W[f"{t}|ban|{s}"] += sign * w
            W[f"{t}|allow|{s}"] -= sign * w
    return dict(W)


def rule(T, states, domain, k):
    """RULE for a test task. states: {key of a context: the activations at the last token of the prompt}, as an array for each"""
    return sum(w * states[key] for key, w in weights(T, domain, k).items())


def test_tasks():
    """-> [(task, domain, kind of prohibition)] of the 40 test tasks"""
    with lzma.open(os.path.join(ROOT, "tasks", "tasks.json.xz"), "rt", encoding="utf-8") as f:
        D = json.load(f)
    names = list(D["tasks"]) if "tasks" in D else list(D)
    return [(n, n.split("_")[0], {"solver": "method"}.get(n.split("_")[1], n.split("_")[1])) for n in names]


def main():
    T = tasks()
    C = contexts(T)
    if "--write" in sys.argv:
        with lzma.open(PACK, "wb", preset=9 | lzma.PRESET_EXTREME) as f:
            f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in C).encode())
    print(f"{len(C)} contexts of {len(T)} tasks, {sum(c['own'] for c in C)} with one of the task's own two sentences\n")
    print(f"{'test task':22}{'tasks behind RULE':>18}{'pairs':>8}")
    for name, domain, k in test_tasks():
        use = behind(T, domain, k)
        print(f"{re.sub('_[0-9]+$', '', name):22}{len(use):>18}{len(pairs(T, use)):>8}")


if __name__ == "__main__":
    main()
