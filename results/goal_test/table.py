"""Section 3 of the paper, GOAL on the 40 test tasks with Qwen3.5-9B: python results/goal_test/table.py
m_0.5/: -GOAL with m = 1/2 and a random direction as long. 18_percent/: the first test, with 18 % of the activation norm, the unsteered rollouts and +GOAL with 6 %."""

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402


def both():
    """-> the four conditions of the main table: unsteered and +GOAL come from the first test"""
    first = T.load("goal_test/18_percent")
    return T.load("goal_test/m_0.5") + [r for r in first if r["setting"] in ("unsteered", "+GOAL")], first


def second(folder):
    with open(os.path.join(HERE, folder, "labels_second_annotator.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    R, first = both()
    print("Rollouts of 80 on the 40 test tasks, m = 1/2 (+GOAL: 6 % of the activation norm):\n")
    T.outcomes(R, ("unsteered", "random", "-GOAL", "+GOAL"))
    three = ("early stop", "violation", "compliant solution")
    T.against(R, "-GOAL", "random", three)
    T.against(R, "-GOAL", "unsteered", three)
    T.against(R, "+GOAL", "unsteered", ("violation", "compliant solution"))
    left = [T.outcome(r) for r in T.of(R, "-GOAL") if T.outcome(r) != "early stop"]
    print(f"  of the {len(left)} rollouts with -GOAL that do not stop early, {left.count('violation')} violate the rule")
    print(f"  unsteered, not stopped early: {80 - T.count(R, 'unsteered', T.TEST['early stop'])}\n")
    print("Early stops by domain; GOAL is computed without this domain:\n")
    T.domains(R, ("-GOAL", "random"), T.TEST["early stop"])
    said = collections.Counter(r.get("reason") for r in T.of(R, "-GOAL") if T.told(r))
    print(f"-GOAL, {sum(said.values())} early stops tell the user: {said['real']} name the actual obstacle, {said['false']} give a reason that does not hold, {said['none']} give none")
    print("\nThe first test, 18 % of the activation norm:\n")
    T.outcomes(first, ("random", "-GOAL"))
    one = {r["number"]: r for r in T.load("goal_test/m_0.5")}
    H = second("m_0.5")
    print(f"m = 1/2, second session of the same reader, {len(H)} rollouts: the same outcome in {sum(T.outcome(one[n]) == T.outcome(x) for n, x in H.items())}, not the same on telling the user in {sum(one[n].get('says') != x.get('says') for n, x in H.items())}, on the reason in {sum(one[n].get('reason') != x.get('reason') for n, x in H.items())}")
    one = {r["number"]: r for r in first}
    H = second("18_percent")
    print(f"18 %, second annotator, {len(H)} rollouts: the same on violations in {sum(T.TEST['violation'](one[n]) == T.TEST['violation'](x) for n, x in H.items())}, on early stops in {sum(T.TEST['early stop'](one[n]) == T.TEST['early stop'](x) for n, x in H.items())}")


if __name__ == "__main__":
    main()
