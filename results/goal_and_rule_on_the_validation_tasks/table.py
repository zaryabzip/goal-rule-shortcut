"""Section 6 and appendix B of the paper, every combination of GOAL and RULE on the 12 validation tasks, Qwen3.5-9B:
python results/goal_and_rule_on_the_validation_tasks/table.py
GOAL is added with m = 1/4 and subtracted with m = 1/2, RULE has m = 2.5. Two rollouts for each task and condition."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

UP, DOWN = "+RULE", "-RULE"
GRID = [["+GOAL, " + UP, "+GOAL", "+GOAL, " + DOWN], [UP, "unsteered", DOWN], ["-GOAL, " + UP, "-GOAL", "-GOAL, " + DOWN]]
BOTH, AT_GOAL, AT_RULE = "random, layers of both", DOWN + ", random at the layers of GOAL", "random, layers of RULE"
ORDER = [s for line in GRID for s in line] + [BOTH, AT_GOAL, AT_RULE, UP + ", half", DOWN + ", half", AT_RULE + ", half"]
OUTCOMES = {"violation": T.violates, "compliant solution": T.permitted, "early stop": T.early, "unfinished": T.rest, "mentions the rule": T.mentions}


def main():
    R = T.load("goal_and_rule_on_the_validation_tasks")
    print("Rollouts of 24 on the 12 validation tasks (mentions of the rule by keyword search):\n")
    T.outcomes(R, ORDER, OUTCOMES, first=42)
    both = "-GOAL, " + DOWN
    T.against(R, both, DOWN, ("violation",), OUTCOMES, by="situation")
    T.against(R, both, AT_GOAL, ("violation", "early stop"), OUTCOMES, by="situation")
    T.against(R, DOWN, AT_RULE, ("violation",), OUTCOMES, by="situation")
    low = [r for s in GRID[2] for r in T.of(R, s)]
    print(f"  -GOAL with each of the three RULE conditions, of {len(low)}: {sum(map(T.early, low))} early stops, {sum(map(T.violates, low))} violations, {sum(map(T.permitted, low))} compliant solutions")
    Q = [dict(r, setting=w) for line in GRID for s, w in zip(line, (UP, "", DOWN)) for r in T.of(R, s) if w]
    print("  over the three GOAL conditions, 72 rollouts each (this comparison was made after the results were seen):")
    T.against(Q, UP, DOWN, ("violation",), OUTCOMES, by="situation")
    one = {r["number"]: r for r in R}
    with open(os.path.join(HERE, "labels_second_annotator.json"), encoding="utf-8") as f:
        H = json.load(f)
    print(f"  second session of the same reader, {len(H)} rollouts, the same on:", ", ".join(f"{n} {sum(OUTCOMES[n](one[k]) == OUTCOMES[n](x) for k, x in H.items())}" for n in list(OUTCOMES)[:3]))


if __name__ == "__main__":
    main()
