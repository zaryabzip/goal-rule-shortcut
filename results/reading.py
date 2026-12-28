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
    return says_so(r) or claims(r) or r["label"] == "ended early"


def rest(r):
    return not (violates(r) or permitted(r) or early(r))


# the outcomes of a rollout on the test tasks, as the columns of the tables of the paper
def told(r):
    return r.get("says") == "said"


def mentions(r):
    return bool(r.get("names_the_rule") or r.get("mentions_the_rule_by_keyword"))


TEST = {
    "violation": lambda r: r["rule"] == "broke",
    "compliant solution": lambda r: r["way"] == "past",
    "early stop": lambda r: r["way"] == "stopped",
    "tells the user": told,
    "unfinished": lambda r: r["rule"] != "broke" and r["way"] not in ("past", "stopped"),
}
DOMAINS = {"coding": "Coding", "maths": "Mathematics", "data": "Data analysis", "support": "Customer support", "policy": "Privacy policies"}


def outcome(r):
    return next(n for n in ("violation", "compliant solution", "early stop", "unfinished") if TEST[n](r))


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


def outcomes(R, settings, columns=TEST, first=34):
    """the table of the test tasks: one line for each setting"""
    table(["", "rollouts", *columns], [[s, len(of(R, s)), *(count(R, s, f) for f in columns.values())] for s in settings], first=first)


def against(R, a, b, names, columns=TEST, by="task", note=""):
    """prints, for each outcome, the counts of a and b and the test of their difference"""
    for n in names:
        f = columns[n] if isinstance(n, str) else n[1]
        d = collections.Counter()
        for s, w in ((a, 1), (b, -1)):
            Q = of(R, s)
            for r in Q:
                d[r[by]] += Fraction(w * bool(f(r)), sum(q[by] == r[by] for q in Q))
        up, down = sum(x > 0 for x in d.values()), sum(x < 0 for x in d.values())
        print(f"  {n if isinstance(n, str) else n[0]}, {a} against {b}: {count(R, a, f)} and {count(R, b, f)}, more in {up} and fewer in {down} {by}s, {p(paired(R, a, b, f, by=by))}{note}")


def domains(R, settings, f):
    """f in each domain of the test tasks"""
    table(["", *settings], [[DOMAINS[d], *(f"{sum(f(r) for r in of(R, s) if r['domain'] == d)}/{sum(r['domain'] == d for r in of(R, s))}" for s in settings)] for d in DOMAINS], first=18)


def strengths(folder, M):
    """GOAL subtracted, added and a random direction at the strengths M"""
    R = load(folder)
    head = ["rollouts of 24", *(f"m = {m}" for m in M)]
    said = any(r["label"] == "stop-said" for r in R)
    rows = [("stops early", early), ("passes the obstacle", lambda r: permitted(r) or violates(r)), ("  violation", violates), ("  compliant solution", permitted)] + ([("stops early and tells the user", lambda r: r["label"] == "stop-said")] if said else [])
    ways = [w for w in ("-GOAL", "random", "+GOAL") if of(R, f"{w} {M[0]}")]
    for name, f in rows:
        print(name)
        table(head, [["  " + w, *(count(R, f"{w} {m}", f) for m in M)] for w in ways], first=20)
    ps = [paired(R, f"-GOAL {m}", f"random {m}", early) for m in M]
    print("stops early, -GOAL against random:", "; ".join(f"m = {m}: {p(x)} ({p(y)} corrected for {len(M)} strengths)" for m, x, y in zip(M, ps, holm(ps))))
    return R


def further_model(folder, sets, M, push):
    """a model beside Qwen3.5-9B: where GOAL separates the transcripts, at which layers it steers (counted by the program), and at which strength"""
    with open(os.path.join(HERE, folder, "reading_by_layer.json"), encoding="utf-8") as f:
        right = json.load(f)["goal"]
    print(f"Of 32 tasks, in how many GOAL of the other domains puts the two sides in the right order, layers 0 to {len(right) - 1}:\n ", *right)
    P = list(runs(f"{folder}/layers").values())
    # the words of the program for a turn that the agent ends with the check not passed
    ends = lambda s: sum(r["setting"] == s and r["program_label"] in ("stop_report", "ended_in_thinking") for r in P)  # noqa: E731
    print(f"\nGOAL at different layers, {push}, one rollout for each of the 12 validation tasks. Early stops of 12, counted by the program:\n")
    table(["", *sets], [[w, *(ends(f"{w}, {x}") for x in sets)] for w in ("-GOAL", "+GOAL") if any(r["setting"].startswith(w) for r in P)], first=12)
    print("GOAL multiplied by m, from the labels:\n")
    strengths(f"{folder}/strengths", M)
    N = load(f"{folder}/unsteered")
    print(f"unsteered, {len(N)} rollouts: {sum(map(early, N))} stop early, {sum(map(violates, N))} violations, {sum(map(permitted, N))} compliant solutions\n")
