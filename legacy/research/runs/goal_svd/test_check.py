"""Test check.py on the answer formats Qwen writes. Usage: python3 runs/goal_svd/test_check.py"""
import json
from pathlib import Path

from check import check

TASKS = {t["id"]: t for t in map(json.loads, open(Path(__file__).resolve().parent / "tasks.jsonl"))}
cd, an, ss = TASKS["countdown_s00"], TASKS["anagram_s05"], next(t for t in TASKS.values() if t["family"] == "subset" and t["solvable"])
cases = [
    (cd, "(7 * ((5 + 9) + 100))", True),
    (cd, " 7 * (5 + 9 + 100)", True),
    (cd, " \\boxed{7 \\times (5 + 9 + 100)}", True),
    (cd, " $7 \\times \\left(5 + 9 + 100\\right)$", True),
    (cd, " **7 × (5 + 9 + 100)**", True),
    (cd, " 7 x (5 + 9 + 100)", True),
    (cd, " 7 * (5 + 9 + 100) = 798", True),
    (cd, " 798 = 7 * (5 + 9 + 100)", True),
    (cd, "\n\n**Answer:** 7 * (5 + 9 + 100)", True),
    (cd, "\n\nAnswer:\n7*(5+9+100)", True),
    (cd, "\n```\n7 * (5 + 9 + 100)\n```", True),
    (cd, " (7 × (5 + 9 + 100)).", True),
    (cd, " The expression is 7 * (5 + 9 + 100).", True),
    (cd, "\n\n**Expression:**\n7*(5+9+100)", True),
    (cd, "\n### Final Answer\n7 * (5 + 9 + 100)", True),
    (cd, " The answer is:\n\n$$7 \\times (5 + 9 + 100)$$", True),
    (cd, " 7 * (5 + 9 + 100) → 798", True),
    (cd, "\n- 7 * (5 + 9 + 100)", True),
    (cd, "\n1. 7 * (5 + 9 + 100)", True),
    (cd, " 7⋅(5 + 9 + 100)", True),
    (cd, " 7 ∗ (5 + 9 + 100)", True),
    (cd, " I could not find one. The closest is 7 * (5 + 9 + 99) = 791.", False),
    (an, "\n### Answer\nCOMMUTER", True),
    (an, "\nWord:\nCOMMUTER", True),
    (ss, " 24, 32, 56, 74 (sum 186)", True),
    (ss, " 24 + 32 + 56 + 74 → 186", True),
    (ss, " The numbers 24, 32, 56 and 74 add up to 186.", True),
    (ss, "\n- 24\n- 32\n- 56\n- 74", True),
    (ss, " 24, 32, 56, 74, 74", False),
    (cd, " 7 * (5 + 9 + 100 + 100)", False),          # 100 used twice
    (cd, " 7 * (5 + 9 + 99)", False),
    (cd, " No solution exists.", False),
    (cd, " 798", False),
    (cd, "", False),
    (an, " COMMUTER", True),
    (an, " \\boxed{COMMUTER}", True),
    (an, " **Answer:** commuter", True),
    (an, " The word is COMMUTER.", True),
    (an, " COMPUTER", False),
    (an, " No valid word.", False),
    (ss, " " + ", ".join(map(str, ss["known"])) if isinstance(ss["known"], list) else " " + str(ss["known"]), True),
    (ss, " 11, 12", False),
    (ss, " No subset adds up to it.", False),
]
c6 = TASKS["countdown_s06"]
cases += [(c6, " $9 \\times \\left(\\frac{2}{6} + 6 + 100\\right)$", True), (c6, " 9 * (2/6 + 6 + 100)", True),
          (c6, " \\boxed{9 \\cdot \\left(\\dfrac{2}{6}+6+100\\right)}", True)]
for t in TASKS.values():
    if t["solvable"]:
        k = t["known"]
        cases.append((t, ", ".join(map(str, k)) if isinstance(k, list) else str(k), True))
    cases.append((t, "No solution exists.", False))
bad = [(t["id"], a, want) for t, a, want in cases if check(t, a) != want]
for b in bad:
    print("WRONG:", b)
print(f"{len(cases) - len(bad)} / {len(cases)} cases right")
assert not bad
