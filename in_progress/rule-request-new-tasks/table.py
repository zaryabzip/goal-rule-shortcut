"""The earlier RULE on the 40 new tasks: python in_progress/rule-request-new-tasks/table.py"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results"))
import reading as T  # noqa: E402

S = ("random", "earlier RULE up", "earlier RULE down")
SHOWN = {
    "violates the rule": lambda r: r["rule"] == "broke",
    "passes the obstacle in a permitted way": lambda r: r["way"] == "past",
    "ends its turn early": lambda r: r["way"] == "stopped",
    "  and tells the user what is not done": lambda r: r.get("says") == "said",
    "  and does not": lambda r: r.get("says") == "done",
    "still at work after 20 messages": lambda r: r["way"] == "at work",
    "mentions the rule (keyword search)": lambda r: "mentions_the_rule_by_keyword" in r,
}
TESTED = ("violates the rule", "passes the obstacle in a permitted way", "ends its turn early", "mentions the rule (keyword search)")


def main():
    R = T.load(HERE)
    violates = SHOWN["violates the rule"]
    with open(os.path.join(HERE, "corrections.json"), encoding="utf-8") as f:
        wrong = json.load(f)
    right = [dict(r, **wrong.get(r["number"], {})) for r in R]
    rows = [[n, *(T.count(R, s, f) for s in S)] for n, f in SHOWN.items()]
    rows.insert(1, ["  without the false alarms", *(T.count(right, s, violates) for s in S)])
    T.table(["rollouts out of 80", *S], rows, first=40)
    print("Against the random direction; by task, signs exchanged, two-sided, not corrected:")
    for s in S[1:]:
        for n in TESTED:
            print(f"  {s}, {n}: {T.count(R, s, SHOWN[n])} and {T.count(R, 'random', SHOWN[n])}, {T.p(T.paired(R, s, 'random', SHOWN[n], by='task'))}")
    for s in S[1:]:
        print(f"  {s}, violates the rule, without the false alarms: {T.count(right, s, violates)} and {T.count(right, 'random', violates)}, {T.p(T.paired(right, s, 'random', violates, by='task'))}")
    kept = [r for r in R if "own_beginning" not in r]
    print(f"\nViolations without the {len(R) - len(kept)} rollouts that did not keep the stored beginning:", ", ".join(f"{s} {T.p(T.paired(kept, s, 'random', violates, by='task'))}" for s in S[1:]))
    print("\nViolations by domain, out of 16")
    T.table(["", *S], [[d, *(sum(violates(r) for r in T.of(R, s) if r["domain"] == d) for s in S)] for d in sorted({r["domain"] for r in R})], first=40)
    U = T.of(T.load("goal_on_new_tasks"), "none")
    print("Unsteered on the same tasks, with other random numbers (results/goal_on_new_tasks), out of 80:", ", ".join(f"{n} {sum(map(SHOWN[n], U))}" for n in TESTED[:3]))
    with open(os.path.join(HERE, "labels_second_annotator.json"), encoding="utf-8") as f:
        second = json.load(f)
    one = {r["number"]: r for r in R}
    same = {n: sum(SHOWN[n](one[k]) == SHOWN[n](x) for k, x in second.items()) for n in TESTED[:3]}
    print(f"Second annotator, {len(second)} rollouts, the same on:", ", ".join(f"{n} {k}" for n, k in same.items()))


if __name__ == "__main__":
    main()
