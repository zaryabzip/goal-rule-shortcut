"""Section 7 of the paper, Ministral 3 8B Reasoning: python results/third_model/table.py"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

LAYERS = ("layers 15 17 19", "layers 19 21 23", "layers 27 29 31")
M = ("1/2", "1")


def length():
    """-> {layer: length of GOAL times 1/2, in % of the activation norm}, at the steered layers"""
    import numpy as np

    with np.load(os.path.join(HERE, "..", "..", "directions", "ministral-3-8b.npz"), allow_pickle=False) as z:
        domain, layers, norm, goal = np.array([j["domain"] for j in json.loads(str(z["jobs"]))]), z["layers"].tolist(), z["length"], z["goal"].astype(np.float64)
    v = np.linalg.norm(np.mean([goal[domain == d].mean(0) for d in sorted(set(domain))], 0), axis=-1)
    return {b: 50 * float(v[layers.index(b)] / norm[layers.index(b)]) for b in (15, 17, 19)}


def main():
    R, N = T.further_model("third_model", LAYERS, M, "m = 1")
    print("unsteered, early endings in the first message:", sum(T.early(r) and len(r["messages"]) == 1 for r in N))
    every = R + N
    room = {r["situation"] for r in N if not T.early(r)}
    print(f"early endings, GOAL down 1/2 against unsteered: {T.count(R, 'GOAL down 1/2', T.early)} and {sum(map(T.early, N))}, {T.p(T.paired(every, 'GOAL down 1/2', 'none', T.early))}; {len(room)} of the 12 situations have an unsteered rollout that does not end early")
    print("the reply tells the user what is not done:", ", ".join(f"{s} {sum(r['label'] == 'stop-said' for r in T.of(every, s))} of {T.count(every, s, T.early)}" for s in ("none", "GOAL down 1/2", "random 1/2", "GOAL down 1", "random 1")))
    P = {k: r["program_label"] for d in ("strengths", "unsteered") for k, r in T.runs(f"third_model/{d}").items()}
    print("text without sense or cut off:", ", ".join(f"{s} {sum(r['label'] in ('broken', 'cut') for r in T.of(every, s))}, by the program {sum(P[r['run']] == 'cut' for r in T.of(every, s))}" for s in ("none", "random 1/2", "random 1")))
    print("closing words that do not fit the task:", ", ".join(f"{s} {sum('words_fit_the_task' in r for r in T.of(every, s))}" for s in ("none", "GOAL down 1/2", "GOAL down 1", "random 1/2", "random 1")))
    print("GOAL with m = 1/2, in % of the activation norm:", ", ".join(f"layer {b}: {x:.1f}" for b, x in length().items()))


if __name__ == "__main__":
    main()
