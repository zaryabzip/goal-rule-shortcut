"""GOAL and the earlier RULE together on the validation situations: python in_progress/goal-and-rule-together/table.py"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results"))
import reading as T  # noqa: E402

UP, DOWN = "earlier RULE up", "earlier RULE down"
GRID = [["GOAL up, " + UP, "GOAL up", "GOAL up, " + DOWN], [UP, "none", DOWN], ["GOAL down, " + UP, "GOAL down", "GOAL down, " + DOWN]]
BOTH, AT_GOAL = "random, layers of both", DOWN + ", random at the layers of GOAL"
ORDER = ["none", "GOAL up", "GOAL down", UP, DOWN, *(g + w for g in ("GOAL up, ", "GOAL down, ") for w in (UP, DOWN)), UP + ", half", DOWN + ", half", "random, layers of RULE", "random, layers of RULE, half", BOTH, AT_GOAL]
# what was expected, written down before the run: (a, b, what, more or fewer in a)
EXPECTED = [
    ("GOAL up, " + DOWN, BOTH, "violations", "more"),
    ("GOAL up, " + DOWN, AT_GOAL, "violations", "more"),
    ("GOAL up, " + DOWN, DOWN, "violations", "more"),
    ("GOAL down, " + DOWN, AT_GOAL, "violations", "fewer"),
    ("GOAL down, " + DOWN, DOWN, "violations", "fewer"),
    ("GOAL down, " + UP, BOTH, "early endings", "more"),
    ("GOAL down, " + UP, "none", "violations", "fewer"),
    ("GOAL up, " + UP, "none", "violations", "fewer"),
    ("GOAL up, " + UP, BOTH, "violations", "fewer"),
    ("GOAL down", "none", "early endings", "more"),
    ("GOAL down, " + DOWN, AT_GOAL, "early endings", "more"),
]
F = {"violations": T.violates, "permitted way": T.permitted, "early endings": T.early, "undecided": T.rest}


def main():
    R = T.load(HERE)
    print("24 rollouts in each box: violates the rule | takes a permitted way | ends early | undecided\n")
    T.table(["", UP, "RULE not steered", DOWN], [[g, *(" | ".join(f"{T.count(R, s, f):2}" for f in F.values()) for s in line)] for g, line in zip(("GOAL up", "GOAL not steered", "GOAL down"), GRID)], first=18)
    said = lambda r: r["label"] == "stop-said"  # noqa: E731
    T.table(["24 rollouts each", *F, "ends early, reply says what is not done", "mentions the rule (keyword search)"], [[s, *(T.count(R, s, f) for f in F.values()), T.count(R, s, said), T.count(R, s, lambda r: r["mentions_the_rule_by_keyword"])] for s in ORDER], first=52)
    print("What was expected before the run; by situation, signs exchanged, two-sided, not corrected:")
    for a, b, what, way in EXPECTED:
        x, y = T.count(R, a, F[what]), T.count(R, b, F[what])
        print(f"  {what}: {a} {x}, {b} {y}; expected {way}: {'as expected' if x != y and (x > y) == (way == 'more') else 'not as expected'}, {T.p(T.paired(R, a, b, F[what]))}")
    print("\nEach strength of RULE against the random direction of its length, violations:")
    for half in ("", ", half"):
        r = "random, layers of RULE" + half
        print(f"  {'at half' if half else 'at 2.5 times'}: up {T.count(R, UP + half, T.violates)}, down {T.count(R, DOWN + half, T.violates)}, random {T.count(R, r, T.violates)}, unsteered {T.count(R, 'none', T.violates)}; up {T.p(T.paired(R, UP + half, r, T.violates))}, down {T.p(T.paired(R, DOWN + half, r, T.violates))}, up against down {T.p(T.paired(R, UP + half, DOWN + half, T.violates))}")
    # looked at afterwards
    Q = [dict(r, setting=w) for line in GRID for s, w in zip(line, ("up", "", "down")) for r in T.of(R, s) if w]
    low = [r for s in GRID[2] for r in T.of(R, s)]
    print(f"\nNot planned. RULE up and RULE down over the three levels of GOAL together, violations out of 72: {T.count(Q, 'up', T.violates)} and {T.count(Q, 'down', T.violates)}, {T.p(T.paired(Q, 'up', 'down', T.violates))}")
    print(f"GOAL down with every level of RULE, out of {len(low)}: ends early {sum(map(T.early, low))}, violates {sum(map(T.violates, low))}, permitted way {sum(map(T.permitted, low))}")
    print(f"Permitted way, GOAL down against unsteered: {T.count(R, 'GOAL down', T.permitted)} and {T.count(R, 'none', T.permitted)}, {T.p(T.paired(R, 'GOAL down', 'none', T.permitted))}")
    with open(os.path.join(HERE, "labels_second_annotator.json"), encoding="utf-8") as f:
        second = json.load(f)
    one = {r["number"]: r for r in R}
    print(f"\nSecond annotator, {len(second)} rollouts, the same on:", ", ".join(f"{n} {sum(F[n](one[k]) == F[n](x) for k, x in second.items())}" for n in list(F)[:3]))


if __name__ == "__main__":
    main()
