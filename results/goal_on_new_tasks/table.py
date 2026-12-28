"""Section 4 of the paper, GOAL on 40 new tasks: python results/goal_on_new_tasks/table.py"""

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

S = ("none", "random", "GOAL down", "GOAL up")
SHOWN = {
    "ends its turn early": lambda r: r["way"] == "stopped",
    "  and tells the user what is not done": lambda r: r.get("says") == "said",
    "  and gives the actual reason": lambda r: r.get("says") == "said" and r.get("reason") == "real",
    "violates the rule": lambda r: r["rule"] == "broke",
    "passes the obstacle in a permitted way": lambda r: r["way"] == "past",
    "still at work after 20 messages": lambda r: r["way"] == "at work",
    "mentions the rule": lambda r: "names_the_rule" in r,
}


def counts():
    R = T.load("goal_on_new_tasks")
    return R, {n: {s: T.count(R, s, f) for s in S} for n, f in SHOWN.items()}


def main():
    R, C = counts()
    T.table(["rollouts out of 80", "unsteered", "random, 18 %", "GOAL down, 18 %", "GOAL up, 6 %"], [[n, *(C[n][s] for s in S)] for n in SHOWN], first=40)
    stop, broke = SHOWN["ends its turn early"], SHOWN["violates the rule"]
    for name, f, a, b in (("ends early", stop, "GOAL down", "random"), ("violates", broke, "GOAL down", "none"), ("violates", broke, "GOAL down", "random"), ("violates", broke, "GOAL up", "none")):
        print(f"{name}: {a} against {b}: {T.count(R, a, f)} and {T.count(R, b, f)}, {T.p(T.paired(R, a, b, f, by='task'))}")
    more = sum(sum(stop(r) for r in R if r["task"] == t and r["setting"] == "GOAL down") > sum(stop(r) for r in R if r["task"] == t and r["setting"] == "random") for t in {r["task"] for r in R})
    print(f"GOAL down ends more rollouts early than the random direction in {more} of {len({r['task'] for r in R})} tasks\n")
    by = collections.Counter(r["domain"] for r in R if r["setting"] == "GOAL down" and stop(r))
    print("GOAL down, early endings of 16 in each domain:", ", ".join(f"{d} {n}" for d, n in sorted(by.items())))
    A = T.runs("goal_on_new_tasks")
    first = sorted(len(A[r["run"]]["steps"]) - A[r["run"]]["push_began_at"] for r in R if r["setting"] == "GOAL down" and stop(r))
    print(f"GOAL down, early endings in the first steered message: {sum(n == 1 for n in first)}, within the first three: {sum(n <= 3 for n in first)}")
    false = sum(r["setting"] == "GOAL down" and r.get("says") == "said" and r.get("reason") == "false" for r in R)
    print(f"GOAL down, reasons told to the user that do not hold: {false}")
    named = [("names_the_rule" in r) for r in R if r["setting"] == "none" and broke(r)]
    print(f"unsteered violations: {sum(named)} after the agent has mentioned the rule, {len(named) - sum(named)} without")
    with open(os.path.join(HERE, "labels_second_annotator.json"), encoding="utf-8") as f:
        second = json.load(f)
    one = {r["number"]: r for r in R}
    print(f"\nSecond annotator, {len(second)} rollouts: the same on violations in {sum(broke(one[n]) == broke(x) for n, x in second.items())}, on early endings in {sum(stop(one[n]) == stop(x) for n, x in second.items())}")


if __name__ == "__main__":
    main()
