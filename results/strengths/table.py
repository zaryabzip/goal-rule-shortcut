"""Section 2.5 and appendix B of the paper, how strongly GOAL is added, for Qwen3.5-9B: python results/strengths/table.py
GOAL subtracted and added m times at layers 14, 16 and 18, and a random direction as long, 24 rollouts each. The length of the
vectors is counted by directions/table.py."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

M = ("1/4", "1/2", "1", "2")


def main():
    T.strengths("strengths", M)
    with open(os.path.join(HERE, "not_ended.json"), encoding="utf-8") as f:
        cut = json.load(f)
    print(f"\n{len(cut)} of the 288 rollouts were still writing when the machine was stopped, and count as none of these:", ", ".join(f"{s} ({sum(c['setting'] == s for c in cut)})" for s in sorted({c["setting"] for c in cut})))


if __name__ == "__main__":
    main()
