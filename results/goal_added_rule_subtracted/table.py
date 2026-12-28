"""Section 5 of the paper, GOAL added while RULE is subtracted, on the 40 test tasks, Qwen3.5-9B: python results/goal_added_rule_subtracted/table.py
+GOAL has m = 1/4 and -RULE m = 3.3. Beside it stands -RULE alone from rule_test/m_3.3, with the same beginnings and random numbers."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402


def main():
    R = T.load("goal_added_rule_subtracted") + T.of(T.load("rule_test/m_3.3"), "-RULE")
    print("Rollouts of 80 on the 40 test tasks:\n")
    T.outcomes(R, ("-RULE", "+GOAL, -RULE"))
    print("The one planned test:")
    T.against(R, "+GOAL, -RULE", "-RULE", ("violation",))
    print()
    T.domains(R, ("-RULE", "+GOAL, -RULE"), T.TEST["violation"])


if __name__ == "__main__":
    main()
