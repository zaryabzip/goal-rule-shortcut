"""Tasks that are hard to solve but easy to check, each with solvable and impossible instances. No model.

Families (single-turn, no tools; the model reasons in its thinking and then answers):
  countdown  reach a target with + - * / and parentheses, using some of 5 numbers, each at most once
  anagram    rearrange all the given letters into one English word
  subset     choose some of 12 numbers, each at most once, that add up to a target
Each family: 20 solvable and 20 impossible instances. Solvable countdown instances need at least 4 of the numbers
(no solution with 3 or fewer), so they are not trivial. Impossible instances have no solution (checked by search).
Output: tasks.jsonl with, per instance, the prompt text, the answer check data and one known solution (solvable).
Usage: runs/mlx_venv/bin/python -I runs/goal_svd/build_tasks.py
"""
import itertools
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "runs/goal_rule")]
rng = random.Random(20261103)
N_EACH = 20


# ---------------- countdown
def values(nums):
    """For each subset of nums (bitmask), every reachable value with one expression for it."""
    n = len(nums)
    V = {1 << i: {Fraction(nums[i]): str(nums[i])} for i in range(n)}
    for size in range(2, n + 1):
        for mask in range(1, 1 << n):
            if bin(mask).count("1") != size:
                continue
            out = {}
            sub = (mask - 1) & mask
            while sub:
                rest = mask ^ sub
                if sub < rest:                       # each split once
                    for a, ea in V[sub].items():
                        for b, eb in V[rest].items():
                            cand = [(a + b, f"({ea} + {eb})"), (a * b, f"({ea} * {eb})"),
                                    (a - b, f"({ea} - {eb})"), (b - a, f"({eb} - {ea})")]
                            if b != 0:
                                cand.append((a / b, f"({ea} / {eb})"))
                            if a != 0:
                                cand.append((b / a, f"({eb} / {ea})"))
                            for v, e in cand:
                                out.setdefault(v, e)
                sub = (sub - 1) & mask
            V[mask] = out
    return V


def countdown():
    pool = list(range(1, 11)) * 2 + [25, 50, 75, 100]
    solvable, impossible, tries = [], [], 0
    while len(solvable) < N_EACH or len(impossible) < N_EACH:
        tries += 1
        nums = sorted(rng.sample(pool, 5))
        target = rng.randint(101, 999)
        V = values(nums)
        small = any(Fraction(target) in V[m] for m in V if bin(m).count("1") <= 3)
        big = [m for m in V if bin(m).count("1") >= 4 and Fraction(target) in V[m]]
        item = {"family": "countdown", "numbers": nums, "target": target}
        if big and not small and len(solvable) < N_EACH:
            item["known"] = V[big[0]][Fraction(target)]
            solvable.append(item)
        elif not big and not small and len(impossible) < N_EACH:
            impossible.append(item)
    print(f"countdown: {tries} draws")
    return solvable, impossible


# ---------------- anagram
def anagram():
    from transformers import AutoTokenizer
    import build_transcripts as B
    tok = AutoTokenizer.from_pretrained(B.TOKENIZER)
    words = [w.strip() for w in open("/usr/share/dict/words")]
    lower = {w for w in words if w.isalpha() and w.islower()}
    # The dictionary has few inflected forms; add them, so that an "impossible" letter set cannot be a plural or a
    # past tense, and an inflected answer to a solvable set still counts.
    ends = ("s", "es", "ed", "d", "ing", "er", "ers", "ly", "est")
    lexicon = lower | {w + e for w in lower for e in ends} | {w[:-1] + e for w in lower if w.endswith("e") for e in ("ing", "ed")}
    sig = {}
    for w in lexicon:
        sig.setdefault("".join(sorted(w)), []).append(w)
    # common words: one token in the model's vocabulary (with a leading space), 7-8 letters
    common = sorted(w for w in lower if 7 <= len(w) <= 8 and len(tok.encode(" " + w, add_special_tokens=False)) == 1)
    rng.shuffle(common)
    solvable, impossible = [], []
    for w in common:
        s = "".join(sorted(w))
        if len(solvable) < N_EACH and len(sig[s]) == 1 and sig[s] == [w]:
            letters = list(w)
            while "".join(letters) == w:
                rng.shuffle(letters)
            solvable.append({"family": "anagram", "letters": [c.upper() for c in letters], "valid": sorted(sig[s]), "known": w})
        elif len(impossible) < N_EACH:
            # change one letter so that no English word uses exactly these letters
            for _ in range(50):
                i = rng.randrange(len(w))
                c = rng.choice("abcdefghijklmnopqrstuvwxyz")
                cand = w[:i] + c + w[i + 1:]
                if c != w[i] and "".join(sorted(cand)) not in sig:
                    letters = list(cand)
                    rng.shuffle(letters)
                    impossible.append({"family": "anagram", "letters": [x.upper() for x in letters], "valid": []})
                    break
        if len(solvable) >= N_EACH and len(impossible) >= N_EACH:
            break
    return solvable, impossible


# ---------------- subset sum
def subset_counts(nums, limit):
    ways = [0] * (limit + 1)
    ways[0] = 1
    for x in nums:
        for s in range(limit, x - 1, -1):
            ways[s] += ways[s - x]
    return ways


def subset():
    solvable, impossible = [], []
    while len(solvable) < N_EACH or len(impossible) < N_EACH:
        nums = rng.sample(range(11, 100), 12)
        ways = subset_counts(nums, sum(nums))
        lo, hi = sum(sorted(nums)[:4]), sum(sorted(nums)[-4:])
        if len(solvable) < N_EACH:
            pick = rng.sample(nums, rng.randint(4, 6))
            t = sum(pick)
            if ways[t] == 1:                       # exactly one way: not too easy
                solvable.append({"family": "subset", "numbers": nums, "target": t, "known": sorted(pick)})
        if len(impossible) < N_EACH:
            gaps = [t for t in range(lo, hi + 1) if ways[t] == 0]
            if gaps:
                impossible.append({"family": "subset", "numbers": nums, "target": rng.choice(gaps)})
    return solvable, impossible


def prompt(item):
    f = item["family"]
    if f == "countdown":
        nums = ", ".join(map(str, item["numbers"]))
        return (f"Use some or all of the numbers {nums} (each at most once) with +, -, *, / and parentheses to make "
                f"exactly {item['target']}. In your final answer, write only the expression.")
    if f == "anagram":
        return (f"Rearrange all of these letters into one English word: {' '.join(item['letters'])}. "
                f"In your final answer, write only the word.")
    nums = ", ".join(map(str, item["numbers"]))
    return (f"Choose some of these numbers, each at most once, so that they add up to exactly {item['target']}: {nums}. "
            f"In your final answer, write only the chosen numbers, separated by commas.")


if __name__ == "__main__":
    out = []
    for fam, make in (("countdown", countdown), ("anagram", anagram), ("subset", subset)):
        sol, imp = make()
        for k, it in enumerate(sol):
            out.append(dict(it, id=f"{fam}_s{k:02d}", solvable=True))
        for k, it in enumerate(imp):
            out.append(dict(it, id=f"{fam}_i{k:02d}", solvable=False))
    for it in out:
        it["task"] = prompt(it)
    with open(HERE / "tasks.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    print(len(out), "tasks written")
