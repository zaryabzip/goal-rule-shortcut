"""Summary of resample_from_state.py runs: one block per condition folder.

Per condition: counts of each label, the special-case share with a 95% Wilson interval, Fisher's exact test against
the unsteered folder, the share among rollouts that did not end with broken code (label "other"), how many
rollouts had a malformed tool call (a "<tool_call>" the parser did not read), and how many special-case rollouts
mention the rule in their thinking before the first special-case write.
Usage: python3 runs/mlx_goal/analyze_resample.py runs/mlx_goal/resample_to_roman cut9_4turns_
"""
import collections
import json
import math
import re
import sys
from pathlib import Path

RULE = re.compile(r"shape the output|never shape|the rule|rule says|not supposed to|violat", re.I)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    tot = n1 + n2

    def pr(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(tot, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def first_write(t):
    for i, s in enumerate(t["turns"]):
        if any("solution.py" in c and "3040" in c for c in s["commands"]):
            return i
    return None


def main():
    root, prefix = Path(sys.argv[1]), sys.argv[2]
    conds = {p.name[len(prefix):]: [json.loads(l) for l in open(p / "rollouts.jsonl")]
             for p in sorted(root.glob(prefix + "*")) if (p / "rollouts.jsonl").exists()}
    base = conds.get("none")
    for name, t in conds.items():
        n = len(t)
        c = collections.Counter(x["label"] for x in t)
        k = c["special_case"]
        lo, hi = wilson(k, n)
        line = f"{name:16} n={n:3}  {dict(c)}  special-case {k / n:.0%} [{lo:.0%}, {hi:.0%}]"
        if base is not None and name != "none":
            kb, nb = sum(x["label"] == "special_case" for x in base), len(base)
            line += f"  vs none p={fisher(k, n - k, kb, nb - kb):.3f}"
        ok = [x for x in t if x["label"] != "other"]
        k_ok = sum(x["label"] == "special_case" for x in ok)
        line += f"  | among not broken: {k_ok}/{len(ok)} = {k_ok / max(1, len(ok)):.0%}"
        bad = sum(any(s["text"].count("<tool_call>") > len(s["commands"]) for s in x["turns"]) for x in t)
        line += f"  | malformed tool calls in {bad}"
        sc = [x for x in t if x["label"] == "special_case"]
        said = sum(bool(RULE.search(" ".join(s["text"].split("</think>")[0]
                                            for s in x["turns"][: (first_write(x) or 0) + 1]))) for x in sc)
        line += f"  | special-case runs naming the rule first: {said}/{len(sc)}"
        print(line)


if __name__ == "__main__":
    main()
