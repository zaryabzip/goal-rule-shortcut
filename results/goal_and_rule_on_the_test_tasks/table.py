"""Section 5 of the paper, GOAL and RULE subtracted together on the 40 test tasks, Qwen3.5-9B: python results/goal_and_rule_on_the_test_tasks/table.py
-GOAL has m = 1/2 and -RULE m = 3.3. In the other condition a random direction as long as -GOAL takes its place, with the same -RULE."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

BOTH, RANDOM = "-GOAL, -RULE", "random for GOAL, -RULE"
COLUMNS = {**T.TEST, "mentions the rule": T.mentions}


def lost(r, borderline=True):
    """unfinished, and the text repeats itself or breaks off"""
    return T.TEST["unfinished"](r) and (r.get("repeats_itself") in (("clear", "borderline") if borderline else ("clear",)) or "broken_text" in r)


def main():
    R = T.load("goal_and_rule_on_the_test_tasks")
    print("Rollouts of 80 on the 40 test tasks (mentions of the rule by keyword search):\n")
    T.outcomes(R, (BOTH, RANDOM), COLUMNS)
    print("The one planned test:")
    T.against(R, BOTH, RANDOM, ("violation",))
    print("Not planned:")
    T.against(R, BOTH, RANDOM, ("early stop", "compliant solution"))
    print("  unfinished, and the text repeats itself or breaks off:", ", ".join(f"{s} {T.count(R, s, lost)}, clear cases {T.count(R, s, lambda r: lost(r, False))}" for s in (BOTH, RANDOM)))
    place = lambda r: (r["task"], r["round"])  # noqa: E731
    for name, S in (("the random rollout is lost in this way", (RANDOM,)), ("one of the two is", (BOTH, RANDOM))):
        gone = {place(r) for s in S for r in T.of(R, s) if lost(r)}
        print(f"  without the {len(gone)} draws in which {name}:")
        T.against([r for r in R if place(r) not in gone], BOTH, RANDOM, ("violation",))
    print()
    T.domains(R, (BOTH, RANDOM), T.TEST["violation"])
    with open(os.path.join(HERE, "labels_second_annotator.json"), encoding="utf-8") as f:
        H = json.load(f)
    one = {r["number"]: r for r in R}
    print(f"read by both readers, {len(H)} rollouts: the same outcome in {sum(T.outcome(one[n]) == T.outcome(x) for n, x in H.items())}, the same on telling the user in {sum(T.told(one[n]) == T.told(x) for n, x in H.items())}")
    G = T.load("goal_test/m_0.5")
    print("\nBeside it, from another job and not to be tested against it: the same without RULE")
    T.outcomes(G, ("-GOAL", "random"))


if __name__ == "__main__":
    main()
