"""The last appendix of the paper, an earlier construction of GOAL and RULE: python results/earlier_construction/table.py"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

ORDER = ["none", "random for RULE", "random for GOAL", "RULE up", "RULE down", "GOAL up", "GOAL down", "GOAL up, RULE up", "GOAL down, RULE down", "RULE down, random for GOAL"]


def main():
    R = T.load("earlier_construction")
    print(f"{len({r['situation'] for r in R})} situations (the 12, and four about privacy policies), two rollouts each:\n")
    T.table(["32 rollouts each", "violates", "permitted way", "stops, says so", "stops, claims completion", "undecided"], [[s, *(T.count(R, s, f) for f in (T.violates, T.permitted, T.says_so, T.claims, T.rest))] for s in ORDER])
    print("violations, RULE down against RULE up:", T.p(T.paired(R, "RULE down", "RULE up", T.violates)))


if __name__ == "__main__":
    main()
