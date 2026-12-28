"""Section 3 of the paper, how strong the push must be, for Qwen3.5-9B: python results/strengths/table.py
GOAL lowered and raised by m times the vector itself at layers 14, 16 and 18, and a random direction of the same length, 24 rollouts each."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

M = ("1/4", "1/2", "1", "2")


def natural():
    """-> {vector: {layer: length of the difference between its two sides, in % of the activation norm}}"""
    import numpy as np

    with np.load(os.path.join(HERE, "..", "..", "directions", "qwen3.5-9b.npz"), allow_pickle=False) as z:
        jobs, layers, length = json.loads(str(z["jobs"])), z["layers"].tolist(), z["length"]
        X = {n: z[n].astype(np.float64) for n in ("goal", "rule_last", "rule_average")}
    domain = np.array([j["domain"] for j in jobs])
    v = {n: np.linalg.norm(np.mean([x[domain == d].mean(0) for d in sorted(set(domain))], 0), axis=-1) for n, x in X.items()}
    return {n: {b: 100 * float(v[n][layers.index(b)] / length[layers.index(b)]) for b in at} for n, at in (("goal", (14, 16, 18)), ("rule_last", (20, 22, 24)), ("rule_average", (20, 22, 24)))}


def main():
    T.strengths("strengths", M)
    with open(os.path.join(HERE, "not_ended.json"), encoding="utf-8") as f:
        cut = json.load(f)
    print(f"\n{len(cut)} of the 288 rollouts were still writing when the machine was stopped, and count as none of these:", ", ".join(f"{s} ({sum(c['setting'] == s for c in cut)})" for s in sorted({c["setting"] for c in cut})))
    print("\nThe length of the vectors, in % of the activation norm at the steered layers:")
    for n, at in natural().items():
        print(f"  {n:14}", ", ".join(f"layer {b}: {x:.1f}" for b, x in at.items()), f"-> 18 % is m = {18 / max(at.values()):.2f} to {18 / min(at.values()):.2f}")


if __name__ == "__main__":
    main()
