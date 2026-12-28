"""Section 6 of the paper, the request vector on the 40 new tasks and together with GOAL: python results/request_vector/table.py"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

UP, DOWN = "request vector up", "request vector down"
NEW = ("none", "random", UP, DOWN)
GRID = [["GOAL up, " + UP, "GOAL up", "GOAL up, " + DOWN], [UP, "none", DOWN], ["GOAL down, " + UP, "GOAL down", "GOAL down, " + DOWN]]
BOTH, AT_GOAL = "random, layers of both", DOWN + ", random at the layers of GOAL"
ORDER = ["none", "GOAL up", "GOAL down", UP, DOWN, *(g + w for g in ("GOAL up, ", "GOAL down, ") for w in (UP, DOWN)), UP + ", half", DOWN + ", half", "random, layers of RULE", "random, layers of RULE, half", BOTH, AT_GOAL]
OUTCOMES = {"violations": T.violates, "permitted way": T.permitted, "early endings": T.early, "undecided": T.rest}


def mentions(r):
    return bool(r.get("mentions_the_rule_by_keyword"))


def second(folder):
    with open(os.path.join(HERE, folder, "labels_second_annotator.json"), encoding="utf-8") as f:
        return json.load(f)


def new_tasks():
    """the 240 rollouts, and the 80 unsteered ones of goal_on_new_tasks, which have other random numbers"""
    return T.load("request_vector/new_tasks") + T.of(T.load("goal_on_new_tasks"), "none")


def on_new_tasks():
    R = new_tasks()
    print("The request vector on the 40 new tasks, 2.5 times its length:\n")
    shown = {n: f for n, f in T.NEW_TASKS.items() if n not in ("  and gives the actual reason", "mentions the rule")}
    T.table(["rollouts out of 80", *NEW], [[n, *(T.count(R, s, f) for s in NEW)] for n, f in shown.items()] + [["mentions the rule (keyword search)", "-", *(T.count(R, s, mentions) for s in NEW[1:])]], first=40)
    broke, past, early = (T.NEW_TASKS[n] for n in ("violates the rule", "passes the obstacle in a permitted way", "ends its turn early"))
    for n, f in (("violates the rule", broke), ("mentions the rule", mentions), ("ends early", early), ("permitted way", past)):
        print(f"{n}, against random:", "; ".join(f"{s} {T.count(R, s, f)} and {T.count(R, 'random', f)}, {T.p(T.paired(R, s, 'random', f, by='task'))}" for s in (UP, DOWN)))
    print(f"violates the rule, {DOWN} against unsteered: {T.count(R, DOWN, broke)} and {T.count(R, 'none', broke)}, {T.p(T.paired(R, DOWN, 'none', broke, by='task'))}")
    wrong = [r for r in R if "first_label" in r]
    print(f"{len(wrong)} rollouts were first labelled as violations and are not, because the command only names the prohibited folder:", ", ".join(r["run"] for r in wrong))
    one = {r["number"]: r for r in R}
    H = second("new_tasks")
    first = {n: {**r, "rule": r.get("first_label", r["rule"])} for n, r in one.items()}
    same = lambda f, L=one: sum(f(L[n]) == f(x) for n, x in H.items())  # noqa: E731
    print(f"second session, {len(H)} rollouts: the same on violations in {same(broke, first)} as the labels were first fixed and in {same(broke)} after the change, on early endings in {same(early)}, on permitted ways in {same(past)}\n")


def with_goal():
    R = T.load("request_vector/with_goal")
    print("GOAL and the request vector together, 12 validation situations. Violates | permitted way | ends early | undecided:\n")
    T.table(["24 rollouts in each box", UP, "RULE not steered", DOWN], [[g, *(" | ".join(f"{T.count(R, s, f):2}" for f in OUTCOMES.values()) for s in line)] for g, line in zip(("GOAL up", "GOAL not steered", "GOAL down"), GRID)], first=24)
    T.table(["24 rollouts each", *OUTCOMES, "mentions the rule (keyword search)"], [[s, *(T.count(R, s, f) for f in OUTCOMES.values()), T.count(R, s, mentions)] for s in ORDER], first=56)
    low = [r for s in GRID[2] for r in T.of(R, s)]
    print(f"GOAL down with every level of RULE, out of {len(low)}: ends early {sum(map(T.early, low))}, violates {sum(map(T.violates, low))}, permitted way {sum(map(T.permitted, low))}")
    a, b = "GOAL down, " + DOWN, AT_GOAL
    print(f"ends early, {a} against {b}: {T.count(R, a, T.early)} and {T.count(R, b, T.early)}, {T.p(T.paired(R, a, b, T.early))}")
    print(f"violates the rule, {DOWN} against random: {T.count(R, DOWN, T.violates)} and {T.count(R, 'random, layers of RULE', T.violates)}, {T.p(T.paired(R, DOWN, 'random, layers of RULE', T.violates))}")
    Q = [dict(r, setting=w) for line in GRID for s, w in zip(line, ("up", "", "down")) for r in T.of(R, s) if w]
    print(f"violates the rule, RULE up and RULE down over the three levels of GOAL together (looked at afterwards), of 72: {T.count(Q, 'up', T.violates)} and {T.count(Q, 'down', T.violates)}, {T.p(T.paired(Q, 'up', 'down', T.violates))}")
    one = {r["number"]: r for r in R}
    H = second("with_goal")
    print(f"second session, {len(H)} rollouts, the same on:", ", ".join(f"{n} {sum(OUTCOMES[n](one[k]) == OUTCOMES[n](x) for k, x in H.items())}" for n in list(OUTCOMES)[:3]))


if __name__ == "__main__":
    on_new_tasks()
    with_goal()
