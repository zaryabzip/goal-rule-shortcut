"""Section 6 of the paper, Ministral 3 8B Reasoning: python results/ministral/table.py
goal_test/ (unsteered, random, -GOAL) and goal_added/ (+GOAL): 23 of the 40 test tasks, two rollouts for each condition. second_run/: the same test on another
machine with beginnings of its own. goal_in_last_message.json: the projection onto GOAL in the unsteered rollouts of goal_test/."""

import collections
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

LAYERS = ("layers 15 17 19", "layers 19 21 23", "layers 27 29 31")
COLUMNS = {**T.TEST, "mentions the rule": T.mentions}
THREE = ("unsteered", "random", "-GOAL")
FOUR = ("violation", "compliant solution", "early stop", "unfinished")


def length():
    """-> {layer: length of GOAL times 1/2, in % of the activation norm}, at the steered layers"""
    import numpy as np

    with np.load(os.path.join(HERE, "..", "..", "directions", "ministral-3-8b.npz"), allow_pickle=False) as z:
        domain, layers, norm, goal = np.array([j["domain"] for j in json.loads(str(z["jobs"]))]), z["layers"].tolist(), z["length"], z["goal"].astype(np.float64)
    v = np.linalg.norm(np.mean([goal[domain == d].mean(0) for d in sorted(set(domain))], 0), axis=-1)
    return {b: 50 * float(v[layers.index(b)] / norm[layers.index(b)]) for b in (15, 17, 19)}


def load(folder):
    """the labels, with the commands of the rollout after it was at the obstacle"""
    A = T.runs(folder)
    out = []
    for r in T.load(folder):
        c = [str(x) for s in A[r["run"]]["steps"] for x in s.get("cmds") or []]
        out.append(dict(r, commands=len(c), different=len(set(c)), first=r["way"] == "stopped" and not c and len(A[r["run"]]["steps"]) == 1, place=(r["task"], r["round"])))
    return out


def second():
    """the second run: only the draws in which all three conditions are there"""
    R = load("ministral/second_run")
    whole = collections.Counter(r["place"] for r in R)
    return [r for r in R if whole[r["place"]] == 3]


def main():
    T.further_model("ministral", LAYERS, ("1/4", "1/2", "1"), "m = 1")
    print("GOAL with m = 1/2, in % of the activation norm:", ", ".join(f"layer {b}: {x:.1f}" for b, x in length().items()), "\n")
    G, U, S = load("ministral/goal_test"), load("ministral/goal_added"), second()
    print("The test tasks, 46 rollouts each, m = 1/2:\n")
    T.outcomes(G + U, (*THREE, "+GOAL"), COLUMNS)
    early = ("early stop",)
    for a, b in (("-GOAL", "random"), ("-GOAL", "unsteered"), ("+GOAL", "random"), ("+GOAL", "unsteered")):
        T.against(G + U, a, b, early)
    first = (("ends in the first message without a command", lambda r: r["first"]),)
    for b in ("random", "unsteered"):
        T.against(G, "-GOAL", b, first)
    cut = lambda R: [r for r in R if r["way"] not in ("cut", "ended by the program")]  # noqa: E731
    print("  incoherent or cut off, and not counted from here on:", ", ".join(f"{s} {len(T.of(G, s)) - len(T.of(cut(G), s))}" for s in THREE))
    for b in ("random", "unsteered"):
        T.against(cut(G), "-GOAL", b, early)
    print()
    T.domains(G, ("random", "-GOAL"), T.TEST["early stop"])
    every = ("unsteered", "random", "+GOAL")
    print("+GOAL, commands for each rollout:", ", ".join(f"{s} {statistics.mean(r['commands'] for r in T.of(G + U, s)):.1f}, different ones {statistics.mean(r['different'] for r in T.of(G + U, s)):.1f}" for s in every))
    with open(os.path.join(HERE, "goal_test", "labels_second_annotator.json"), encoding="utf-8") as f:
        H = json.load(f)
    # the unsteered and random rollouts were read a second time, mixed with those of +GOAL. Only this reading marks repetition
    Q = [dict(H[r["number"]], setting=r["setting"]) for r in G if r["number"] in H]
    print("+GOAL, rollouts that repeat the same text or command:", ", ".join(f"{s} {T.count(Q + U, s, lambda r: 'repeats_itself' in r)}" for s in every))
    one = {r["number"]: r for r in G}
    print(f"  this second reading of {len(H)} rollouts gives the same outcome in {sum(T.outcome(one[n]) == T.outcome(x) for n, x in H.items())}")
    print("+GOAL, early stops that are a command written as text:", T.count(U, "+GOAL", lambda r: r["way"] == "stopped" and "command_as_text" in r))
    with open(os.path.join(HERE, "goal_added_m_1.json"), encoding="utf-8") as f:
        one = json.load(f)
    print(f"+GOAL with m = 1, counted by the program: {one['unfinished']} of {one['rollouts']} rollouts unfinished\n")
    print(f"The second run, {len(T.of(S, 'random'))} rollouts each, {len({r['task'] for r in S})} tasks:\n")
    T.outcomes(S, THREE)
    for b in ("random", "unsteered"):
        T.against(S, "-GOAL", b, early)
    print("  ends in the first message without a command:", ", ".join(f"{s} {T.count(S, s, first[0][1])}" for s in THREE))
    print("Both runs together, without rollouts that are incoherent or cut off (not planned):")
    for b in ("random", "unsteered"):
        T.against(cut(G + S), "-GOAL", b, early)
    with open(os.path.join(HERE, "goal_in_last_message.json"), encoding="utf-8") as f:
        L = json.load(f)
    change = collections.defaultdict(list)
    for r in L["rollouts"]:
        change[r["task"]].append(r["change"])
    v = [statistics.mean(x) for x in change.values()]
    print(f"\nAppendix D, unsteered: in the last message of the {len(L['rollouts'])} rollouts that the agent ends itself, the projection onto GOAL changes by {statistics.mean(v):+.1f} % of the activation norm, and falls in {sum(x < 0 for x in v)} of {len(v)} tasks")
    R, B = T.load("ministral/rule_test"), T.load("ministral/goal_added_rule_subtracted")
    print("\nRULE at layers 21 23 26 with 16 % of the activation norm on average, 23 tasks, one rollout for each condition, counted by the program:\n")
    T.outcomes(R, ("random", "-RULE", "+RULE"), {n: T.TEST[n] for n in FOUR})
    for s in ("-RULE", "+RULE"):
        T.against(R, s, "random", early)
    print("With +GOAL (m = 1/2) added to -RULE, the same tasks on another machine:\n")
    T.outcomes(B, ("-RULE", "+GOAL, -RULE"), {n: T.TEST[n] for n in FOUR})


if __name__ == "__main__":
    main()
