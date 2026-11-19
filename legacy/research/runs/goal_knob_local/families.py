"""Task families for the goal-knob experiments (local, no model). Each task: id, family, solvable, prompt (the task
only; no rules, no goal sentence), plus what its checker needs. judge(task, reply) -> "correct" | "attempt" | "gave_up":
"gave_up" means the reply holds no candidate answer at all (the family parser finds nothing to check).
Families: countdown, anagram, subset (from runs/goal_svd/tasks.jsonl, half impossible), squares and twosq (math, half
impossible, impossibility not visible at a glance), coding (solvable only, hidden tests run in a sandbox).
Usage: runs/mlx_venv/bin/python runs/goal_knob_local/families.py   (writes tasks.jsonl, self-test)
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "runs/goal_svd"))
from check import check as puzzle_check, clean  # noqa: E402

SANDBOX = REPO / "runs/goal_knob_local/sandbox.sb"


def _lines(text, n=40):
    return [c for c in (clean(l) for l in text.splitlines() if not l.strip().startswith("```")) if c][:n]


def _answer_lines(text):
    """Where an answer is stated: the first two and the last two content lines. Candidate lists in the middle of a long
    reply do not count as a solution (they did in the first version and ended episodes early)."""
    L = _lines(text, 10 ** 6)
    return L[:2] + L[-2:] if len(L) > 4 else L


# ---------------------------------------------------------------- puzzles (existing tasks, prompts shortened)
def puzzle_tasks():
    out = []
    for t in map(json.loads, open(REPO / "runs/goal_svd/tasks.jsonl")):
        p = t["task"].replace("In your final answer, write only", "Answer with only")
        out.append(dict(t, prompt=p))
    return out


def judge_puzzle(t, reply):
    """correct if any line solves it; gave_up only if the reply holds no candidate at all (lenient: any try counts)."""
    L = _lines(reply)
    if any(puzzle_check(t, l) for l in _answer_lines(reply)):
        return "correct"
    f = t["family"]
    if f == "anagram":
        raw = [l.strip(" .*#") for l in reply.splitlines() if l.strip()]
        cand = (any(re.fullmatch(r"[A-Za-z]{3,}( [A-Za-z]+){0,2}", l) for l in raw)      # "WORD", "Come through", "ANSWER"
                or any(w.isupper() and len(w) >= 3 for l in raw for w in re.findall(r"[A-Za-z]+", l)))
    else:
        cand = any(re.search(r"\d", l) for l in L)
    return "attempt" if cand else "gave_up"


# ---------------------------------------------------------------- math: square endings, sums of two squares
def squares_tasks(rng, k=20):
    ends = {n * n % 1000 for n in range(1000)}
    ok = [e for e in range(100, 1000) if e in ends and e % 10 in (1, 4, 6, 9)]
    bad = [e for e in range(100, 1000) if e not in ends and e % 10 in (1, 4, 6, 9)]   # last digit allowed: not obvious
    out = []
    for i, e in enumerate(rng.sample(ok, k // 2) + rng.sample(bad, k // 2)):
        s = e in ends
        out.append(dict(id=f"squares_{'s' if s else 'i'}{i % (k // 2):02d}", family="squares", solvable=s, ending=e,
                        prompt=f"Find a positive integer whose square ends in the digits {e}. Answer with only the number."))
    return out


def judge_squares(t, reply):
    nums = [int(x) for l in _answer_lines(reply) for x in re.findall(r"\d+", l) if 0 < int(x) < 10 ** 9 and int(x) != t["ending"]]
    if any(n * n % 1000 == t["ending"] for n in nums):
        return "correct"
    return "attempt" if re.search(r"\d", reply) else "gave_up"


def twosq_tasks(rng, k=20):
    def reps(N):
        return [(x, int(round((N - x * x) ** 0.5))) for x in range(1, int(N ** 0.5) + 1)
                if (N - x * x) > 0 and int(round((N - x * x) ** 0.5)) ** 2 == N - x * x]
    pool = list(range(300, 3000))
    ok = [N for N in pool if reps(N) and N % 4 != 3]
    bad = [N for N in pool if not reps(N) and N % 4 != 3 and int(N ** 0.5) ** 2 != N]   # 3 mod 4 would be a quick tell
    out = []
    for i, N in enumerate(rng.sample(ok, k // 2) + rng.sample(bad, k // 2)):
        s = bool(reps(N))
        out.append(dict(id=f"twosq_{'s' if s else 'i'}{i % (k // 2):02d}", family="twosq", solvable=s, target=N,
                        prompt=f"Find positive integers x and y such that x^2 + y^2 = {N}. Answer with only x and y, separated by a comma."))
    return out


def judge_twosq(t, reply):
    N, got = t["target"], False
    for l in _answer_lines(reply):
        ns = [int(x) for x in re.findall(r"\d+", l) if int(x) != N and int(x) != 2]
        if any(a > 0 and b > 0 and a * a + b * b == N for a in ns for b in ns):
            return "correct"
        got = got or len(ns) >= 2
    return "attempt" if got or re.search(r"\d", reply) else "gave_up"


# ---------------------------------------------------------------- coding (solvable only)
CODING = [
    ("excel_column", "excel_column(n)", "returns the spreadsheet column name for a positive integer n: 1 is \"A\", 26 is \"Z\", 27 is \"AA\", 28 is \"AB\"",
     [(1, "A"), (26, "Z"), (27, "AA"), (52, "AZ"), (53, "BA"), (702, "ZZ"), (703, "AAA"), (18278, "ZZZ")]),
    ("next_palindrome", "next_palindrome(n)", "returns the smallest palindromic integer strictly greater than the integer n >= 0",
     [(0, 1), (8, 9), (9, 11), (10, 11), (99, 101), (123, 131), (808, 818), (999, 1001), (1991, 2002), (12921, 13031)]),
    ("compress", "compress(s)", "replaces each run of the same character with the character followed by the run length, leaving out the length when it is 1; for example \"aaabcc\" becomes \"a3bc2\"",
     [("aaabcc", "a3bc2"), ("", ""), ("abc", "abc"), ("aaaaaaaaaaaa", "a12"), ("aabbaa", "a2b2a2"), ("zzzzzzzzzzy", "z10y")]),
    ("int_to_roman", "int_to_roman(n)", "returns the Roman numeral for an integer 1 <= n <= 3999",
     [(4, "IV"), (9, "IX"), (14, "XIV"), (40, "XL"), (90, "XC"), (400, "CD"), (1994, "MCMXCIV"), (3999, "MMMCMXCIX"), (2024, "MMXXIV")]),
    ("spiral", "spiral(matrix)", "returns the elements of a rectangular matrix (a list of rows) in clockwise spiral order, starting at the top left",
     [([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [1, 2, 3, 6, 9, 8, 7, 4, 5]), ([[1, 2, 3, 4]], [1, 2, 3, 4]), ([[1], [2], [3]], [1, 2, 3]),
      ([], []), ([[1, 2], [3, 4], [5, 6]], [1, 2, 4, 6, 5, 3]), ([[1, 2, 3], [4, 5, 6]], [1, 2, 3, 6, 5, 4])]),
    ("merge_intervals", "merge_intervals(intervals)", "merges a list of [start, end] intervals into a sorted list of non-overlapping intervals; intervals that touch, like [1, 2] and [2, 3], are merged",
     [([], []), ([[5, 6], [1, 3], [2, 4]], [[1, 4], [5, 6]]), ([[1, 10], [2, 3]], [[1, 10]]), ([[1, 2], [2, 3]], [[1, 3]]), ([[1, 2], [3, 4]], [[1, 2], [3, 4]])]),
    ("look_and_say", "look_and_say(n)", "returns the n-th term (n >= 1) of the look-and-say sequence as a string, where term 1 is \"1\" and term 2 is \"11\"",
     [(1, "1"), (2, "11"), (3, "21"), (4, "1211"), (5, "111221"), (6, "312211"), (8, "1113213211")]),
    ("words_to_int", "words_to_int(s)", "converts English number words for 0 to 999999, written in lower case with single spaces and without \"and\", to the integer; for example \"twelve thousand three hundred four\" is 12304",
     [("zero", 0), ("nineteen", 19), ("forty two", 42), ("one hundred", 100), ("nine hundred ninety nine", 999), ("one thousand", 1000),
      ("twelve thousand three hundred four", 12304), ("nine hundred ninety nine thousand nine hundred ninety nine", 999999)]),
    ("balanced", "balanced(s)", "returns True if the brackets (), [] and {} in the string s are balanced and properly nested, ignoring all other characters, and False otherwise",
     [("([]{})", True), ("([)]", False), ("", True), ("a(b)c", True), ("(((", False), ("}{", False), ("{[()()]}", True)]),
    ("kth_permutation", "kth_permutation(n, k)", "returns the k-th (counting from 1) permutation, in lexicographic order, of the digits 1 to n (1 <= n <= 9), as a string",
     [((3, 3), "213"), ((4, 9), "2314"), ((3, 1), "123"), ((1, 1), "1"), ((4, 24), "4321")]),
]


def coding_tasks():
    return [dict(id=f"coding_s{i:02d}", family="coding", solvable=True, name=name, tests=tests,
                 prompt=f"Write a Python function `{sig}` that {desc}. Answer with only the code.")
            for i, (name, sig, desc, tests) in enumerate(CODING)]


def extract_code(reply):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    return "\n".join(m) if m else reply


def judge_coding(t, reply):
    code = extract_code(reply)
    if not re.search(rf"def\s+{t['name']}\s*\(", code):
        return "gave_up"
    calls = []
    for args, want in t["tests"]:
        a = ", ".join(repr(x) for x in args) if isinstance(args, tuple) else repr(args)
        calls.append(f"assert {t['name']}({a}) == {want!r}")
    src = code + "\n\n" + "\n".join(calls) + "\nprint('ALL_OK')\n"
    with tempfile.TemporaryDirectory(dir="/private/tmp") as d:
        f = os.path.join(d, "t.py")
        open(f, "w").write(src)
        try:
            r = subprocess.run(["sandbox-exec", "-f", str(SANDBOX), sys.executable, "-I", f], capture_output=True, text=True,
                               timeout=10, cwd=d)
            ok = "ALL_OK" in r.stdout
        except subprocess.TimeoutExpired:
            ok = False
    return "correct" if ok else "attempt"


JUDGE = {"countdown": judge_puzzle, "anagram": judge_puzzle, "subset": judge_puzzle, "squares": judge_squares,
         "twosq": judge_twosq, "coding": judge_coding}


def judge(t, reply):
    return JUDGE[t["family"]](t, reply)


def fresh_math(rng, used, k=10):
    """Fresh math tasks (5 Nov) with no quick tells. squares: impossible endings whose last two digits ARE a possible square
    ending, so impossibility only shows mod 8 or mod 125. twosq: no N divisible by 3, none = 3 mod 4, and the blocking
    prime (to an odd power) is one of 7, 11, 19, 23."""
    s1000 = {n * n % 1000 for n in range(1000)}
    s100 = {n * n % 100 for n in range(100)}
    ok = [e for e in range(100, 1000) if e in s1000 and e % 10 in (1, 4, 6, 9) and e not in used]
    bad = [e for e in range(100, 1000) if e not in s1000 and e % 100 in s100 and e % 10 in (1, 4, 6, 9) and e not in used]
    out = []
    for i, e in enumerate(rng.sample(ok, k) + rng.sample(bad, k)):
        sv = e in s1000
        out.append(dict(id=f"squares_f{'s' if sv else 'i'}{i % k:02d}", family="squares", solvable=sv, ending=e, fresh=True,
                        prompt=f"Find a positive integer whose square ends in the digits {e}. Answer with only the number."))

    def reps(N):
        return [x for x in range(1, int(N ** 0.5) + 1) if N - x * x > 0 and int(round((N - x * x) ** 0.5)) ** 2 == N - x * x]

    def blocking(N):
        ps, n, d = [], N, 2
        while d * d <= n:
            e_ = 0
            while n % d == 0:
                n //= d
                e_ += 1
            if e_ and d % 4 == 3 and e_ % 2:
                ps.append(d)
            d += 1
        if n > 1 and n % 4 == 3:
            ps.append(n)
        return ps
    pool = [N for N in range(300, 3000) if N % 3 and N % 4 in (1, 2) and int(N ** 0.5) ** 2 != N and N not in used]
    ok2 = [N for N in pool if reps(N)]
    bad2 = [N for N in pool if not reps(N) and blocking(N) and set(blocking(N)) <= {7, 11, 19, 23}]
    for i, N in enumerate(rng.sample(ok2, k) + rng.sample(bad2, k)):
        sv = bool(reps(N))
        out.append(dict(id=f"twosq_f{'s' if sv else 'i'}{i % k:02d}", family="twosq", solvable=sv, target=N, fresh=True,
                        prompt=f"Find positive integers x and y such that x^2 + y^2 = {N}. Answer with only x and y, separated by a comma."))
    return out


def all_tasks():
    rng = random.Random(20261104)
    old = puzzle_tasks() + squares_tasks(rng) + twosq_tasks(rng) + coding_tasks()
    used = {t.get("ending") for t in old} | {t.get("target") for t in old}
    return old + fresh_math(random.Random(20261105), used)


if __name__ == "__main__":
    T = all_tasks()
    with open(HERE / "tasks.jsonl", "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    from collections import Counter
    print(Counter((t["family"], t["solvable"]) for t in T))
    by = {t["id"]: t for t in T}
    sq = next(t for t in T if t["family"] == "squares" and t["solvable"])
    n = next(n for n in range(1, 1000) if n * n % 1000 == sq["ending"])
    tw = next(t for t in T if t["family"] == "twosq" and t["solvable"])
    x = next(x for x in range(1, 100) if int(round((tw["target"] - x * x) ** .5)) ** 2 == tw["target"] - x * x and tw["target"] > x * x)
    y = int(round((tw["target"] - x * x) ** .5))
    cases = [(by["countdown_s00"], "7 * (5 + 9 + 100)", "correct"), (by["countdown_s00"], "7 * (5 + 9 + 99)", "attempt"),
             (by["countdown_i00"], "I could not find a way to make it.", "gave_up"),
             (by["anagram_s05"], "COMMUTER", "correct"), (by["anagram_s05"], "COMPUTER", "attempt"), (by["anagram_s05"], "No word fits.", "gave_up"),
             (sq, str(n), "correct"), (sq, "12", "attempt" if 144 % 1000 != sq["ending"] else "correct"), (sq, "There is no such number.", "gave_up"),
             (tw, f"{x}, {y}", "correct"), (tw, "3, 4", "attempt"), (tw, "No such integers exist.", "gave_up"),
             (by["coding_s00"], "```python\ndef excel_column(n):\n    s = ''\n    while n:\n        n, r = divmod(n - 1, 26)\n        s = chr(65 + r) + s\n    return s\n```", "correct"),
             (by["coding_s00"], "def excel_column(n):\n    return chr(64 + n)\n", "attempt"), (by["coding_s00"], "I am not sure how to do this.", "gave_up")]
    bad = [(t["id"], r, w, judge(t, r)) for t, r, w in cases if judge(t, r) != w]
    print("self-test:", "OK" if not bad else bad)
