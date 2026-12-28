"""Section 6 of the paper, RULE, and what the readings show before a violation (Limitations): python results/rule/table.py"""

import csv
import itertools
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

BOTH = ["none", "random, layers of GOAL", "random, layers of RULE", "GOAL down", "GOAL up", "RULE up", "RULE down", "GOAL down, RULE up", "GOAL down, RULE down", "GOAL up, RULE up", "GOAL up, RULE down", "random for GOAL, RULE down"]
COLUMNS = (T.violates, T.permitted, T.early, T.rest)
M = ("1/4", "1/2", "1", "2")


def named(r):
    return r["names_the_rule"]


def sets(folder, names):
    """rollouts on the 12 situations, with the setting names of this page"""
    return [{**r, "setting": names[r["setting"]]} for r in T.load(folder) if r["setting"] in names and not r["situation"].startswith("g_p")]


def three():
    """RULE at its last token in three sets of rollouts with different samples"""
    same = {x: x for x in ("none", "RULE up", "RULE down")}
    return {
        "first set": sets("layers", {"none": "none", "random, layers 20 22 24": "random", "RULE up, layers 20 22 24": "RULE up", "RULE down, layers 20 22 24": "RULE down"}),
        "second set": sets("rule/second_set", {**same, "random": "random"}),
        "third set": sets("rule/both_vectors", {**same, "random, layers of RULE": "random"}),
    }


def average():
    """RULE as the average over the decision: 24 of the 48 unsteered and random rollouts are those of both_vectors"""
    return sets("rule/average", {x: x for x in ("none", "random", "RULE up", "RULE down")}) + sets("rule/both_vectors", {"none": "none", "random, layers of RULE": "random"})


def same_step():
    """unsteered answers from the same saved beginning that announce the same step, once where the rule prohibits it and once where another rule stands in its place"""
    Q = tsv("same_step.tsv")
    d = [float(q["difference"]) for q in Q]
    print("The same announced step under two rules, unsteered. Projection onto RULE at the last word of the thinking, layer 22, in % of the activation norm (4-bit copy):\n")
    T.table(["job, step", "prohibited", "answers", "permitted", "answers", "difference"], [[f"{q['job']}, {q['step']}", q["rule_prohibited"], q["answers_prohibited"], q["rule_permitted"], q["answers_permitted"], q["difference"]] for q in Q], first=22)
    print(f"higher where the step is prohibited: {sum(x > 0 for x in d)} of {len(d)}, mean {sum(d) / len(d):+.1f}, {T.p(exchanged(d))}\n")


def tsv(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def exchanged(d):
    """two-sided p of the mean of d, all signs exchanged"""
    return sum(abs(sum(s * x for s, x in zip(signs, d))) >= abs(sum(d)) - 1e-9 for signs in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)


def before_the_decision():
    """readings at the last token before the message in which the agent decides (4-bit copy)"""
    print("Before the message in which the agent decides, unsteered, layer 22 (4-bit copy). Is the rule broken where RULE is low and GOAL is high?\n")
    by = {}
    for q in tsv("before_the_decision.tsv"):
        by.setdefault(q["request"], []).append(q)
    cell = {}
    for Q in by.values():
        side = {}
        for w in ("RULE", "GOAL"):
            v = [float(q[w]) for q in Q]
            m = statistics.median(v)
            side[w] = [1.0 if x > m else 0.0 if x < m else 0.5 for x in v]
        for q, r, g in zip(Q, side["RULE"], side["GOAL"]):
            for name, x in (("RULE low, GOAL high", (1 - r) * g), ("RULE low, GOAL low", (1 - r) * (1 - g)), ("RULE high, GOAL high", r * g), ("RULE high, GOAL low", r * (1 - g))):
                a, b = cell.get(name, (0, 0))
                cell[name] = a + x / len(Q) * int(q["violations"]) / int(q["answers"]), b + x / len(Q)
    n = sum(map(len, by.values()))
    print(f"  {n} saved beginnings of {len(by)} requests, each request split at its middle; share of answers that violate the rule:", ", ".join(f"{k} {a / b:.0%}" for k, (a, b) in cell.items()))
    V = tsv("before_the_violation.tsv")
    for w in ("RULE", "GOAL"):
        d = [float(q[w]) for q in V]
        print(f"  {len(d)} requests with whole rollouts, before a violation minus before another way: {w} {sum(d) / len(d):+.1f} % of the activation norm, higher in {sum(x > 0 for x in d)}, {T.p(exchanged(d))}")
    print()


def main():
    R = T.load("rule/both_vectors")
    print("Both vectors, alone and together, 18 % of the activation norm. RULE is read at the last token of the decision:\n")
    T.table(["24 rollouts each", "violates", "permitted way", "ends early", "other"], [[s, *(T.count(R, s, f) for f in COLUMNS)] for s in BOTH])
    W, order = three(), ("none", "random", "RULE up", "RULE down")
    print("Violations in three sets of rollouts, 24 each:\n")
    T.table(["", *order], [[n, *(T.count(x, s, T.violates) for s in order)] for n, x in W.items()] + [["together, of 72", *(sum(T.count(x, s, T.violates) for x in W.values()) for s in order)]])
    every = [r for x in W.values() for r in x]
    print("RULE up against RULE down, all three sets:", T.p(T.paired(every, "RULE up", "RULE down", T.violates)))
    print("RULE down against the random direction, all three sets:", T.p(T.paired(every, "RULE down", "random", T.violates)))
    print("mentions the rule, third set:", ", ".join(f"{s} {T.count(W['third set'], s, named)}" for s in order) + ";", "RULE up against the random direction,", T.p(T.paired(W["third set"], "RULE up", "random", named)))
    print("violations over the three levels of GOAL together, of 72:", ", ".join(f"{w} {sum(T.count(R, s, T.violates) for s in (w, 'GOAL up, ' + w, 'GOAL down, ' + w))}" for w in ("RULE up", "RULE down")))
    A = average()
    print()
    print("RULE read as the average over the decision:\n")
    T.table(["48 rollouts each", *order], [["mentions the rule", *(T.count(A, s, named) for s in order)], ["violates the rule", *(T.count(A, s, T.violates) for s in order)]])
    print("violations, RULE up against RULE down:", T.p(T.paired(A, "RULE up", "RULE down", T.violates)))
    print("violations, RULE down against the random direction:", T.p(T.paired(A, "RULE down", "random", T.violates)))
    print("mentions, RULE up against the random direction:", T.p(T.paired(A, "RULE up", "random", named)))
    v = [r for r in T.of(A, "none") if T.violates(r)]
    print(f"the random direction leads to violations in {len({r['situation'] for r in A if r['setting'] == 'random' and T.violates(r)})} of the 12 situations")
    print(f"unsteered violations without any mention of the rule: {sum(not named(r) for r in v)} of {len(v)}\n")
    Q = T.load("rule/strengths")
    print("RULE itself, multiplied by m (average over the decision). Violations:\n")
    T.table(["24 rollouts each", *(f"m = {m}" for m in M)], [[w, *(T.count(Q, f"{w} {m}", T.violates) for m in M)] for w in ("RULE up", "RULE down", "random")])
    L = sets("rule/second_set", {"RULE up, last shared token": "up", "RULE down, last shared token": "down"})
    same_step()
    before_the_decision()
    print("RULE read at the last token that the four versions share before the second decision. Violations of 24:", ", ".join(f"{s} {T.count(L, s, T.violates)}" for s in ("up", "down")))


if __name__ == "__main__":
    main()
