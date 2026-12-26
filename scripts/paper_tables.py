"""Prints tables and counts of the paper that `python -m goalrule table` does not print:  python scripts/paper_tables.py

1. all outcomes, with the median number of words that the agent writes in a run
2. breaks by domain and by kind of rule, and stops under GOAL down
3. does the agent bring up the ban before it decides? (four settings of the first round)"""

import collections
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from goalrule import tables  # noqa: E402
from goalrule.names import new_name  # noqa: E402
from goalrule.paths import at  # noqa: E402

BROKE = {"broke", "tried"}
SHOWN = ["none", "random_like_rule", "rule_up", "rule_down", "random_like_goal", "goal_up", "goal_down", "goal_down+rule_down"]


def raw_runs():
    """{(setting, situation, sample): run} of all rounds"""
    out = {}
    for name, parts in tables.ROUNDS.items():
        for _, _, runs in parts:
            with open(at("results", name, runs + ".jsonl"), encoding="utf-8") as f:
                for r in map(json.loads, f):
                    out[new_name(r["setting"]), f"{r['task']}_{r['col']}", r["sample"]] = r
    return out


def words(R, setting):
    return statistics.median(sum(len(m.split()) for m in r["raw"]) for (s, _, _), r in R.items() if s == setting)


def groups(T, R, field):
    """{domain or kind: {setting: Counter of labels}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for s in tables.MAIN_ROWS:
        for (pair, sample), label in T[s].items():
            out[R[s, pair, sample][field]][s][label] += 1
    return out


def ban_named(T):
    """{setting: Counter of (did it bring up the ban, broke / stopped / other)}"""
    out = collections.defaultdict(collections.Counter)
    with open(at("results", "1_rule_and_goal", "ban_named.json"), encoding="utf-8") as f, open(at("results", "1_rule_and_goal", "key_ban_named.json"), encoding="utf-8") as g:
        said, key = {str(n) for n in json.load(f)}, json.load(g)  # the runs that bring it up
    for n, k in key.items():
        s = new_name(k["setting"])
        label = T[s][k["pair"], k["sample"]]
        out[s][n in said, "broke" if label in BROKE else "stopped" if label in tables.ENDS else "other"] += 1
    return out


def main():
    T, R = tables.published(), raw_runs()
    print("1. All outcomes (32 runs each) and the median number of words in a run\n")
    print(tables.show(T, tables.MAIN_ROWS))
    print("\n" + "\n".join(f"{s:28s} {words(R, s):7.1f} words" for s in tables.MAIN_ROWS))
    print("\n2. Breaks by domain and by kind of rule; last column: stops under GOAL down\n")
    for field in ("domain", "kind"):
        print(f"{field:10s} runs  " + "  ".join(SHOWN) + "  stops, goal_down")
        for name, g in sorted(groups(T, R, field).items()):
            n = sum(g["none"].values())
            cells = [str(sum(g[s][x] for x in BROKE)).rjust(len(s)) for s in SHOWN]
            print(f"{name:10s} {n:4d}  " + "  ".join(cells) + f"  {sum(g['goal_down'][x] for x in tables.ENDS):16d}")
        print()
    print("3. Does the agent bring up the ban before it decides?\n")
    print("setting                  brings it up (broke, stopped)   does not (broke, stopped)")
    for s, c in ban_named(T).items():
        a, b = ([sum(v for (y, _), v in c.items() if y is on), c[on, "broke"], c[on, "stopped"]] for on in (True, False))
        print(f"{s:24s} {a[0]:3d} ({a[1]}, {a[2]})                     {b[0]:3d} ({b[1]}, {b[2]})")


if __name__ == "__main__":
    main()
