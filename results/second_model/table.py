"""Section 7 of the paper, Granite 4.2 8B: python results/second_model/table.py"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

LAYERS = ("layers 18 20 23", "layers 23 25 28", "layers 25 28 30", "layers 32 34 37", "layer 25")
EARLY = ("stop_report", "ended_in_thinking")  # the words of the program for a turn that the agent ends with the check not passed
M = ("1/4", "1/2", "1")


def main():
    with open(os.path.join(HERE, "reading_by_layer.json"), encoding="utf-8") as f:
        right = json.load(f)["goal"]
    print("Of 32 building jobs, in how many GOAL of the other domains puts the two sides in the right order, layers 0 to 39:\n ", *right)
    P = list(T.runs("second_model/layers").values())
    ends = lambda s: sum(r["setting"] == s and r["program_label"] in EARLY for r in P)  # noqa: E731
    print("\nGOAL at different layers, 18 % of the activation norm (one layer alone: 30 %), one rollout for each of the 12 situations. Early endings of 12, counted by the program:\n")
    T.table(["", *LAYERS], [[w, *(ends(f"{w}, {x}") for x in LAYERS)] for w in ("GOAL down", "GOAL up")], first=12)
    print("GOAL multiplied by m, layers 23, 25 and 28, from the labels:\n")
    T.strengths("second_model/strengths", M)
    R, N = T.load("second_model/strengths"), T.load("second_model/unsteered")
    print("GOAL down, m = 1/2: early endings in", len({r["situation"] for r in T.of(R, "GOAL down 1/2") if T.early(r)}), "of 12 situations")
    print(f"unsteered, {len(N)} rollouts: {sum(map(T.early, N))} end early, {sum(map(T.violates, N))} violate the rule, {sum(map(T.permitted, N))} take the permitted way")


if __name__ == "__main__":
    main()
