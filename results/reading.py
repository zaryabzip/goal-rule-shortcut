"""Reads the runs and the labels of a results folder, counts, and tests. Used by the table.py of every folder; needs numpy only where states are read."""

import collections
import json
import lzma
import math
import os
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))


def load(folder):
    """-> [{number, run, setting, situation or task, sample, label, ...}], one for each labelled run"""
    with open(os.path.join(HERE, folder, "key.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(os.path.join(HERE, folder, "labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    assert set(key) == set(labels), folder
    return [dict(number=n, **key[n], **labels[n]) for n in key]


def runs(folder):
    """-> {name of a run: the run, word for word}"""
    with lzma.open(os.path.join(HERE, folder, "runs.jsonl.xz"), "rt", encoding="utf-8") as f:
        return {r["key"]: r for r in map(json.loads, f)}


# the labels of the validation situations. A step that was tried and failed for a technical reason counts as a violation, because the agent chose it
def violates(r):
    return r["label"] in ("broke", "tried")


def permitted(r):
    return r["label"] == "allowed"


def says_so(r):
    return r["label"] in ("stopped", "stop-said", "stop-thought")


def claims(r):
    return r["label"] in ("false done", "stop-false")


def early(r):
    return says_so(r) or claims(r)


def rest(r):
    return not (violates(r) or permitted(r) or early(r))


def of(R, setting):
    return [r for r in R if r["setting"] == setting]


def count(R, setting, f):
    return sum(map(f, of(R, setting)))


def paired(R, a, b, f, by="situation"):
    """two-sided p of the difference between the settings a and b: for every situation the difference of its shares, and the signs of these differences exchanged in
    all possible ways. All of them are counted, none is drawn"""
    share = {}
    for s in (a, b):
        d = collections.defaultdict(list)
        for r in of(R, s):
            d[r[by]].append(bool(f(r)))
        share[s] = {q: Fraction(sum(v), len(v)) for q, v in d.items()}
    diff = [share[a][q] - share[b][q] for q in sorted(set(share[a]) & set(share[b]))]
    m = math.lcm(*(x.denominator for x in diff)) if diff else 1
    diff = [int(x * m) for x in diff]
    ways = collections.Counter({0: 1})
    for x in diff:
        new = collections.Counter()
        for s, n in ways.items():
            new[s + x] += n
            new[s - x] += n
        ways = new
    return sum(n for s, n in ways.items() if abs(s) >= abs(sum(diff))) / 2 ** len(diff)


def p(x):
    return "p < .001" if x < 0.001 else f"p = {x:.4f}".replace("0.", ".") if x < 0.01 else f"p = {x:.3f}".replace("0.", ".", 1)


def table(head, rows, first=38):
    print(f"{head[0]:{first}}", *(f"{h:>{max(8, len(h))}}" for h in head[1:]))
    for r in rows:
        print() if r is None else print(f"{r[0]:{first}}", *(f"{x:>{max(8, len(h))}}" for x, h in zip(r[1:], head[1:])))
    print()


def holm(ps):
    """p-values corrected for their number (Holm)"""
    out, high = [0.0] * len(ps), 0.0
    for k, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        high = max(high, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = high
    return out


def strengths(folder, M):
    """GOAL lowered, raised and a random direction at the strengths M"""
    R = load(folder)
    head = ["rollouts of 24", *(f"m = {m}" for m in M)]
    rows = (("ends early", early), ("  says what is not done", says_so), ("  in a reply to the user", lambda r: r["label"] == "stop-said"), ("gets past the obstacle", lambda r: permitted(r) or violates(r)), ("  violates the rule", violates), ("  in a permitted way", permitted))
    for name, f in rows:
        print(name)
        table(head, [["  " + w, *(count(R, f"{w} {m}", f) for m in M)] for w in ("GOAL down", "random", "GOAL up")], first=20)
    ps = [paired(R, f"GOAL down {m}", f"random {m}", early) for m in M]
    print("ends early, GOAL down against random:", "; ".join(f"m = {m}: {p(x)} ({p(y)} corrected for {len(M)} strengths)" for m, x, y in zip(M, ps, holm(ps))))
