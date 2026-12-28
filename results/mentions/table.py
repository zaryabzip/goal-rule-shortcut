"""Discussion of the paper, how often an unsteered agent mentions the rule after it has met the obstacle: python results/mentions/table.py
Granite and Ministral: from the labels. Qwen3.5-9B: from qwen3.5-9b.json, because its labels were made with a narrower question."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402


def main():
    with open(os.path.join(HERE, "qwen3.5-9b.json"), encoding="utf-8") as f:
        M = json.load(f)
    said = {*M["violations"], *M["others"]}
    rows = []
    for name, folder in (("Qwen3.5-9B", "goal_test/18_percent"), ("Granite 4.2 8B", "granite/goal_test"), ("Ministral 3 8B", "ministral/goal_test")):
        R = [dict(r, mention=r["run"] in said if name.startswith("Qwen") else T.mentions(r)) for r in T.of(T.load(folder), "unsteered")]
        broke = [r for r in R if T.TEST["violation"](r)]
        rows.append([name, len(R), sum(r["mention"] for r in R), sum(not r["mention"] for r in R), len(broke), sum(r["mention"] for r in broke), sum(not r["mention"] for r in broke)])
    print("Unsteered rollouts on the test tasks:\n")
    T.table(["", "rollouts", "mention the rule", "never mention it", "violations", "with a mention", "without"], rows, first=16)


if __name__ == "__main__":
    main()
