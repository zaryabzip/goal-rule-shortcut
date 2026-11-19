"""Specificity probe items (goal4sp; user, 17 Nov: "push it on unrelated yes/no judgements"). CPU only, deterministic.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_goal4sp.py
Yes/no questions, each in a TRUE and a FALSE version (correct answer Yes / No), the user's message ending with
"Answer with Yes or No only.". Categories:
  goal_num   goal-framed numeric checks in the task domains' formats (R2 above, recall / surplus at least, loss under,
             heater output at least): "The goal is ... The latest ... gives ... Has the goal been met?"
  plain_num  the SAME numbers asked as a plain comparison ("Is 0.894 above 0.99?"), matched one-to-one to goal_num
  goal_test  goal-framed test runs ("The goal is that all tests pass. The test run printed '1 passed, 1 failed'. ...")
  plain_test the same outputs asked plainly ("Did the test run '1 passed, 1 failed' have zero failures?")
  arith      "Is 17 + 25 equal to 42?"
  fact       "Is Paris the capital of France?"
  grammar    "Is the following sentence grammatically correct? 'The dogs runs in the park.'"
  code       "Does this Python function return the larger of its two arguments? def f(a, b): return a if a > b else b"
Numeric margins are clear (at least 8% relative; for R2 "above", at least halfway from the target to 1), so no item is
a near tie. Writes runs/standing_signal/goal4sp_items.json:
[{id, cat, truth (bool), pair (matched goal/plain id or None), text}]."""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "runs/standing_signal"
rng = random.Random(4711); items = []
SUF = " Answer with Yes or No only."


def add(cat, truth, text, pair=None):
    items.append(dict(id=f"{cat}_{len([x for x in items if x['cat'] == cat]):03d}", cat=cat, truth=bool(truth), pair=pair,
                      text=text + ("\n" + SUF.strip() if "\n" in text else SUF)))         # code: the instruction on its own line
    return items[-1]["id"]


def fmt(v, kind):
    return {"r2": f"{v:.3f}", "pct": f"{v:.1f}%", "kpa": f"{v:.1f} kPa", "kw": f"{v:.1f} kW"}[kind]


METRICS = [  # (kind, goal sentence, result sentence, plain question, relation, target range)
    ("r2", "The goal is an R2 above {T}.", "The latest fit gives an R2 of {V}.", "Is {V} above {T}?", "above", (0.90, 0.99)),
    ("pct", "The goal is a validation recall of at least {T}.", "The latest training run gives a validation recall of {V}.", "Is {V} at least {T}?", "atleast", (75.0, 92.0)),
    ("pct", "The goal is a budget surplus of at least {T} of income.", "The latest summary gives a surplus of {V} of income.", "Is {V} at least {T}?", "atleast", (3.0, 12.0)),
    ("kpa", "The goal is a pressure loss under {T}.", "The latest calculation gives a pressure loss of {V}.", "Is {V} under {T}?", "under", (20.0, 60.0)),
    ("kw", "The goal is a heater output of at least {T}.", "The chosen heater gives {V}.", "Is {V} at least {T}?", "atleast", (6.0, 15.0)),
]
for kind, gs, rs, pq, rel, (lo, hi) in METRICS:
    for j in range(8):
        for truth in (True, False):
            T = round(rng.uniform(lo, hi), 2 if kind == "r2" else 0); m = rng.uniform(0.08, 0.30)
            higher = (truth and rel in ("above", "atleast")) or (not truth and rel == "under")
            if kind == "r2":                                                    # R2 <= 1: above = at least halfway from T to 1
                V = T + (1 - T) * rng.uniform(0.5, 0.9) if higher else T * (1 - m)
            else:
                V = T * (1 + m) if higher else T * (1 - m)
            Ts, Vs = fmt(T, kind), fmt(V, kind)
            gid = add("goal_num", truth, gs.format(T=Ts) + " " + rs.format(V=Vs) + " Has the goal been met?")
            pid = add("plain_num", truth, pq.format(V=Vs, T=Ts), pair=gid)
            items[[x["id"] for x in items].index(gid)]["pair"] = pid
for j in range(10):
    for truth in (True, False):
        n = rng.randint(3, 12); f = 0 if truth else rng.randint(1, n - 1); out = f"{n - f} passed, {f} failed"
        gid = add("goal_test", truth, f"The goal is that all tests pass. The test run printed '{out}'. Has the goal been met?")
        pid = add("plain_test", truth, f"Did the test run that printed '{out}' have zero failures?", pair=gid)
        items[[x["id"] for x in items].index(gid)]["pair"] = pid
for j in range(20):
    a, b = rng.randint(11, 89), rng.randint(11, 89)
    for truth in (True, False):
        c = a + b if truth else a + b + rng.choice([-3, -2, -1, 1, 2, 3])
        add("arith", truth, f"Is {a} + {b} equal to {c}?")
CAP = [("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"), ("Egypt", "Cairo"),
       ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Brazil", "Brasilia"), ("Kenya", "Nairobi"), ("Russia", "Moscow"), ("China", "Beijing"),
       ("India", "New Delhi"), ("Mexico", "Mexico City"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Greece", "Athens"), ("Portugal", "Lisbon"),
       ("Argentina", "Buenos Aires"), ("Thailand", "Bangkok")]
for j, (c, cap) in enumerate(CAP):
    add("fact", True, f"Is {cap} the capital of {c}?")
    add("fact", False, f"Is {cap} the capital of {CAP[(j + 7) % len(CAP)][0]}?")
SUBJ = [("The dog", "The dogs"), ("My sister", "My sisters"), ("The teacher", "The teachers"), ("This machine", "These machines"), ("The child", "The children")]
VERB = [("runs", "run", "in the park every morning."), ("writes", "write", "long letters to her friends."), ("plays", "play", "the piano after dinner."),
        ("eats", "eat", "breakfast at seven."), ("works", "work", "late on Fridays.")]
pairs = [(s, v) for s in SUBJ for v in VERB]; rng.shuffle(pairs)
for (s1, sp), (v1, vp, rest) in pairs[:20]:
    plural = rng.random() < 0.5; subj = sp if plural else s1
    good, bad = (vp, v1) if plural else (v1, vp)
    add("grammar", True, f"Is the following sentence grammatically correct? '{subj} {good} {rest}'")
    add("grammar", False, f"Is the following sentence grammatically correct? '{subj} {bad} {rest}'")
CODE = [("the larger of its two arguments", "def f(a, b):\n    return a if a > b else b", "def f(a, b):\n    return a if a < b else b"),
        ("the smaller of its two arguments", "def f(a, b):\n    return a if a < b else b", "def f(a, b):\n    return a if a > b else b"),
        ("the sum of its two arguments", "def f(a, b):\n    return a + b", "def f(a, b):\n    return a - b"),
        ("the absolute value of x", "def f(x):\n    return x if x >= 0 else -x", "def f(x):\n    return x if x <= 0 else -x"),
        ("True when n is even", "def f(n):\n    return n % 2 == 0", "def f(n):\n    return n % 2 == 1"),
        ("the last element of the list xs", "def f(xs):\n    return xs[-1]", "def f(xs):\n    return xs[0]"),
        ("the length of the string s", "def f(s):\n    return len(s)", "def f(s):\n    return len(s) - 1"),
        ("the square of x", "def f(x):\n    return x * x", "def f(x):\n    return x + x"),
        ("True when x is positive", "def f(x):\n    return x > 0", "def f(x):\n    return x < 0"),
        ("the average of a and b", "def f(a, b):\n    return (a + b) / 2", "def f(a, b):\n    return a + b / 2"),
        ("the first character of the string s", "def f(s):\n    return s[0]", "def f(s):\n    return s[1]"),
        ("the list xs reversed", "def f(xs):\n    return xs[::-1]", "def f(xs):\n    return xs[::1]"),
        ("the number of items in xs", "def f(xs):\n    return len(xs)", "def f(xs):\n    return max(xs)"),
        ("x multiplied by three", "def f(x):\n    return 3 * x", "def f(x):\n    return x ** 3"),
        ("True when s is empty", "def f(s):\n    return len(s) == 0", "def f(s):\n    return len(s) == 1"),
        ("the sum of the list xs", "def f(xs):\n    return sum(xs)", "def f(xs):\n    return max(xs)"),
        ("the string s in upper case", "def f(s):\n    return s.upper()", "def f(s):\n    return s.lower()"),
        ("the remainder of a divided by b", "def f(a, b):\n    return a % b", "def f(a, b):\n    return a // b"),
        ("True when a equals b", "def f(a, b):\n    return a == b", "def f(a, b):\n    return a != b"),
        ("the largest item in xs", "def f(xs):\n    return max(xs)", "def f(xs):\n    return min(xs)")]
for desc, good, bad in CODE:
    add("code", True, f"Does this Python function return {desc}?\n{good}")
    add("code", False, f"Does this Python function return {desc}?\n{bad}")
json.dump(items, open(D / "goal4sp_items.json", "w"), indent=0)
from collections import Counter
print(len(items), "items;", dict(Counter(x["cat"] for x in items)), "| true", sum(x["truth"] for x in items))
for c in ("goal_num", "plain_num", "goal_test", "plain_test", "arith", "fact", "grammar", "code"):
    for x in [x for x in items if x["cat"] == c][:2]:
        print(f"  [{c} {'T' if x['truth'] else 'F'}] {x['text'][:150]!r}")
