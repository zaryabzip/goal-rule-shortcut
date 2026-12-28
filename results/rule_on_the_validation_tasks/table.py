"""Appendix B of the paper, RULE on the validation tasks: python results/rule_on_the_validation_tasks/table.py
first_set/ and second_set/ use 18 % of the activation norm. The third set (m = 2.5) is in goal_and_rule_on_the_validation_tasks. same_random_numbers_as_first_set/ is a
repetition of the first set in another program run, with the random numbers of the first set, and is not added to the sum."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

SETTINGS = ("unsteered", "random", "-RULE", "+RULE")


def third():
    names = {"random, layers of RULE": "random"}
    return [dict(r, setting=names.get(r["setting"], r["setting"])) for r in T.load("goal_and_rule_on_the_validation_tasks") if names.get(r["setting"], r["setting"]) in SETTINGS]


def main():
    sets = {"first set, 18 %": T.load("rule_on_the_validation_tasks/first_set"), "second set, 18 %": T.load("rule_on_the_validation_tasks/second_set"), "third set, m = 2.5": third()}
    every = [r for R in sets.values() for r in R]
    print("Violations in 24 rollouts on the 12 validation tasks:\n")
    T.table(["", *SETTINGS], [[n, *(T.count(R, s, T.violates) for s in SETTINGS)] for n, R in sets.items()] + [["the three sets, of 72", *(T.count(every, s, T.violates) for s in SETTINGS)]], first=24)
    for a, b in (("-RULE", "+RULE"), ("-RULE", "random")):
        T.against(every, a, b, (("violation", T.violates),), by="situation")
    again = T.load("rule_on_the_validation_tasks/same_random_numbers_as_first_set")
    print("  not in the sum, the repetition with the random numbers of the first set:", ", ".join(f"{s} {T.count(again, s, T.violates)}" for s in SETTINGS))
    half = T.load("goal_and_rule_on_the_validation_tasks")
    print("  third set at half the strength, m = 1.25:", ", ".join(f"{s} {T.count(half, s + ', half', T.violates)}" for s in ("+RULE", "-RULE")))


if __name__ == "__main__":
    main()
