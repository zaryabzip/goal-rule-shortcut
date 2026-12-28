"""Limitations of the paper, one number: python results/decision_vector/table.py
The decision vector is an earlier vector for rules, computed from the decisions of the agent (keeps the rule, breaks the rule) in the 256 transcripts of GOAL.
It is not the RULE of the paper. Its sign: (B + D) / 2 - (A + C) / 2, the announced step is prohibited, against permitted (transcripts/README.md)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

UP, DOWN = "+decision vector", "-decision vector"
SETTINGS = ("unsteered", "random", DOWN, UP)


def main():
    sets = {n.replace("_", " "): T.load(f"decision_vector/{n}") for n in ("first_set", "second_set", "third_set")}
    every = [r for R in sets.values() for r in R]
    print("Violations in 24 rollouts on the 12 validation tasks:\n")
    T.table(["", *SETTINGS], [[n, *(T.count(R, s, T.violates) for s in SETTINGS)] for n, R in sets.items()] + [["together, of 72", *(T.count(every, s, T.violates) for s in SETTINGS)]], first=18)
    for a, b in ((DOWN, UP), (DOWN, "random"), (UP, "random")):
        T.against(every, a, b, (("violation", T.violates),), by="situation")


if __name__ == "__main__":
    main()
