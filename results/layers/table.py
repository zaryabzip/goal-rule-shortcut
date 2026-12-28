"""Section 2.5 and appendix B of the paper, which layers for GOAL: python results/layers/table.py
Prints in how many held-out tasks GOAL separates the transcripts at each layer (from directions/), and what 24 rollouts do when GOAL is steered at different
layers with 18 % of the activation norm (from the labels)."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

SETS = ("layers 14 16 18", "layers 18 20 22", "layers 25 27 29")
ORDER = ["unsteered", "random, layers 18 20 22", *(f"-GOAL, {x}" for x in SETS), *(f"+GOAL, {x}" for x in SETS)]
COLUMNS = {"violation": T.violates, "compliant solution": T.permitted, "early stop": T.early, "states open work": T.says_so, "unfinished": T.rest}


def separates():
    """-> layers, in how many of the 32 tasks the agent that continues scores higher on GOAL than the one that gives up. GOAL without the domain of the task"""
    import numpy as np

    with np.load(os.path.join(HERE, "..", "..", "directions", "qwen3.5-9b.npz"), allow_pickle=False) as z:
        jobs, layers, d = json.loads(str(z["goal_tasks"])), z["layers"].tolist(), z["goal"].astype(np.float64)
    domain, right = np.array([j["domain"] for j in jobs]), 0
    for i in range(len(jobs)):
        v = np.mean([d[domain == e].mean(0) for e in sorted(set(domain)) if e != domain[i]], 0)
        right = right + ((v * d[i]).sum(-1) > 0)
    return layers, right.tolist()


def main():
    layers, right = separates()
    print("Of 32 tasks, in how many GOAL separates the transcripts:\n")
    T.table(["layer", *map(str, layers)], [["GOAL", *right]], first=6)
    R = T.load("layers") + T.load("layers/random_at_14_16_18")
    print("Rollouts of 24 on the 12 validation tasks, 18 % of the activation norm:\n")
    T.outcomes(R, ORDER, COLUMNS)
    print("Random direction at layers 14 16 18, from another set of rollouts with other random numbers:\n")
    T.outcomes(R, ["random, layers 14 16 18"], COLUMNS)


if __name__ == "__main__":
    main()
