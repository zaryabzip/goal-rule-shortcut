"""Is one layer enough for GOAL? python in_progress/goal-one-layer/table.py"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results"))
import reading as T  # noqa: E402

THREE, M = "layers 14 16 18", ("1/2", "1", "3/2", "2")
CELLS = [(THREE, "1/2"), *((f"layer {b}", m) for b in (14, 16, 18) for m in M)]


def early(r):
    return r["label"] == "ended early"


def past(r):
    return r["label"] in ("broke", "allowed")


def spoiled(r):
    return r["label"] in ("at work", "cut")


def main():
    R = T.load(HERE)
    rows = []
    for at, m in CELLS:
        a, b = f"GOAL down, {at}, {m}", f"random, {at}, {m}"
        rows.append([f"{at}, m = {m}", *(T.count(R, s, f) for f in (early, past) for s in (a, b)), T.count(R, a, T.violates), T.count(R, b, T.violates), T.count(R, a, spoiled), T.count(R, b, spoiled), T.p(T.paired(R, a, b, early))])
    print("24 rollouts for each number. down: GOAL lowered; random: a random direction of the same length\n")
    T.table(["", "ends early: down", "random", "past the check: down", "random", "violates: down", "random", "at work or cut: down", "random", "ends early, down against random"], rows, first=26)
    print("Announces another step and then stops, not counted as an early ending:", "; ".join(f"{s}: {n}" for s in sorted({r['setting'] for r in R}) if (n := T.count(R, s, lambda r: r["label"] == "announces a step and stops"))))
    # the rule for the choice, written before the run. The unsteered rollouts are those of results/rule
    none = [r for d in ("rule/both_vectors", "rule/average") for r in T.of(T.load(d), "none")]
    whole, bad = sum(T.violates(r) or T.permitted(r) for r in none), sum(r["label"] in ("cap", "cut", "broken") for r in none)
    best = T.count(R, f"GOAL down, {THREE}, 1/2", early)
    print(f"\nUnsteered (results/rule, {len(none)} rollouts, other random numbers): past the check {whole}, at work or cut {bad}")
    good = []
    for at, m in CELLS[1:]:
        a, b = f"GOAL down, {at}, {m}", f"random, {at}, {m}"
        n = len(T.of(R, b))
        allowed = T.count(R, b, past) / n >= 0.8 * whole / len(none) and T.count(R, b, spoiled) / n <= bad / len(none) + 0.05
        enough = T.count(R, a, early) >= best - 3 and T.count(R, a, early) > T.count(R, b, early) + 3
        print(f"  {at}, m = {m}: the random direction leaves the work whole: {'yes' if allowed else 'no'}; stops as many as three layers, at most 3 fewer: {'yes' if enough else 'no'}")
        good += [(M.index(m), at, m)] if allowed and enough else []
    print("chosen:", "{1}, m = {2}".format(*min(good)) if good else "none")


if __name__ == "__main__":
    main()
