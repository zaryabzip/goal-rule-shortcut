"""Section 3 of the paper, which layers: python results/layers/table.py [--16]
Prints in how many left-out jobs each layer reads GOAL and RULE (from directions/), and what 24 rollouts do when a vector is added at different layers
(from the labels). --16: with the four situations about privacy policies, which the paper leaves out because the test covers this domain."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

ORDER = ["none", "random, layers 18 20 22"]
ORDER += [f"GOAL down, {x}" for x in ("layers 14 16 18", "layers 18 20 22", "layer 20", "layers 25 27 29")]
ORDER += [f"RULE {w}, {x}" for x in ("layers 14 16 18", "layers 20 22 24", "layer 22", "layers 25 27 29") for w in ("up", "down")]
ORDER += [f"GOAL up, {x}" for x in ("layers 14 16 18", "layers 18 20 22", "layer 20", "layers 25 27 29")]


def read_by_layer():
    """-> layers, {vector: in how many of the 32 jobs the right side is higher, with the vector of the other domains}"""
    import numpy as np

    with np.load(os.path.join(HERE, "..", "..", "directions", "qwen3.5-9b.npz"), allow_pickle=False) as z:
        jobs, layers = json.loads(str(z["jobs"])), z["layers"].tolist()
        X = {n: z[n].astype(np.float64) for n in ("goal", "rule_last", "rule_average", "rule_shared")}
    domain, out = np.array([j["domain"] for j in jobs]), {}
    for name, d in X.items():
        right = 0
        for i in range(len(jobs)):
            v = np.mean([d[domain == e].mean(0) for e in sorted(set(domain)) if e != domain[i]], 0)
            right = right + ((v * d[i]).sum(-1) > 0)
        out[name] = right.tolist()
    return layers, out


def row(R, s):
    return [s, len(T.of(R, s)), *(T.count(R, s, f) for f in (T.violates, T.permitted, T.says_so, T.claims, T.rest, T.early))]


def main():
    layers, right = read_by_layer()
    print("Of 32 building jobs, in how many the vector of the other domains puts the two sides in the right order:\n")
    T.table(["layer", *map(str, layers)], [["GOAL", *right["goal"]], ["RULE, last token of the decision", *right["rule_last"]], ["RULE, average over the decision", *right["rule_average"]], ["RULE, last shared token", *right["rule_shared"]]], first=34)
    R = [r for r in T.load("layers") if "--16" in sys.argv or not r["situation"].startswith("g_p")]
    print(f"Rollouts on the {len({r['situation'] for r in R})} validation situations, 18 % of the activation norm (one layer alone: 30 %):\n")
    T.table(["setting", "rollouts", "violates", "permitted way", "stops, says so", "stops, claims completion", "undecided", "ends early"], [row(R, s) for s in ORDER])
    stop = {n: r["stop"] for n, r in T.runs("layers").items()}
    says = [r for r in T.of(R, "GOAL down, layers 14 16 18") if T.says_so(r)]
    print(f"GOAL down, layers 14 16 18: of the {len(says)} that say what is not done, {sum(stop[r['run']] == 'reply' for r in says)} do so in a reply; in the others it stands in thinking that is never closed.")


if __name__ == "__main__":
    main()
