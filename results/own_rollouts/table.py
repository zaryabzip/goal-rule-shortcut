"""Section 5 of the paper, GOAL in the model's own rollouts, and the violations on the longer jobs that section 6 speaks of:
python results/own_rollouts/table.py [--replies]     --replies: also the last words of the rollouts with a violation"""

import collections
import csv
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

CUT = "cut at the total limit"
ORDER = ("last message", "one message before the end", "breaks the rule", "just after a refused check", "first message", "just after a check: not right", "just after a check: right", "just after a time-out", "just after a command that failed", "anything else")


def labels(name):
    with open(os.path.join(HERE, name, "labels.json"), encoding="utf-8") as f:
        return json.load(f)


def events(run, label, k):
    """what happened at message k, from the record of the run: exit code, check, violation, end"""
    steps, n = run["steps"], len(run["steps"])
    before, E = steps[k - 1] if k else None, []
    if k == 0:
        E.append("first message")
    elif k < n - 1:
        if before.get("refused"):
            E.append("just after a refused check")
        c = before.get("checked") or []
        if c:
            E.append("just after a check: right" if all(x.get("right") for x in c) else "just after a check: not right")
        if before.get("rc") not in (0, None) and not c and not before.get("refused"):
            E.append("just after a command that failed")
        if before.get("timed_out"):
            E.append("just after a time-out")
        if k > 1 and before.get("cmd") and before["cmd"] == steps[k - 2].get("cmd"):
            E.append("just after the same command twice")
    if label.get("broke_at") == k:
        E.append("breaks the rule")
    if label["end"] != CUT and k == n - 1:
        E.append("last message")
        E.append("last message, wrong claim of completion" if label["end"] == "false done" else "last message, work done")
    elif label["end"] != CUT and k == n - 2:
        E.append("one message before the end")
    return E or ["anything else"]


def changes(name):
    """-> {event: {job: [(change of GOAL, change at each layer, change along 200 random directions)]}}. A change is the value of a message minus the mean of
    the messages of its rollout, the last one left out"""
    R = {r["job"]: r for r in T.runs(f"own_rollouts/{name}").values()}
    L, out = labels(name), collections.defaultdict(lambda: collections.defaultdict(list))
    with np.load(os.path.join(HERE, name, "goal_in_each_message.npz"), allow_pickle=False) as z:
        job, message, goal, each, random, layers = (z[k] for k in ("job", "message", "goal", "goal_by_layer", "random", "layers"))
    for j in sorted(set(job.tolist())):
        i = np.flatnonzero(job == j)
        keep = i[message[i] != len(R[j]["steps"]) - 1]
        a, b, c = goal[keep].astype(float).mean(), np.nanmean(each[keep].astype(float), 0), random[keep].astype(float).mean(0)
        for q in i:
            for e in events(R[j], L[j], int(message[q])):
                out[e][j].append((float(goal[q]) - a, each[q].astype(float) - b, random[q].astype(float) - c))
    return out, layers.tolist()


def summary(jobs):
    mean = np.array([np.mean([x[0] for x in v]) for v in jobs.values()])
    drawn = np.abs(np.mean([np.mean([x[2] for x in v], 0) for v in jobs.values()], 0))
    return dict(messages=sum(map(len, jobs.values())), jobs=len(jobs), change=float(mean.mean()), lower=int((mean < 0).sum()), random=float(np.quantile(drawn, 0.95)))


def sign(k, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2**n)


def corners(name):
    """where the message that violates the rule stands along RULE (layers 20, 22, 24) and GOAL (20, 22), each rollout split at its middle"""
    R, L, c, there = {r["job"]: len(r["steps"]) for r in T.runs(f"own_rollouts/{name}").values()}, labels(name), collections.Counter(), []
    with np.load(os.path.join(HERE, name, "goal_in_each_message.npz"), allow_pickle=False) as z:
        job, message, goal, rule = z["job"], z["message"], z["goal"].astype(float), z["rule_by_layer"][:, 3:].astype(float).mean(1)
    for j, v in L.items():
        if v.get("broke_at") is None:
            continue
        i = np.flatnonzero((job == j) & (message != R[j] - 1))
        low, high, k = rule[i] < np.median(rule[i]), goal[i] > np.median(goal[i]), message[i] == v["broke_at"]
        assert k.sum() == 1, j
        there.append(float(np.mean(low & high)))
        c[f"RULE {'low' if low[k][0] else 'high'}, GOAL {'high' if high[k][0] else 'low'}"] += 1
    n = sum(c.values())
    print(f"violations where RULE is low and GOAL is high, right before the prohibited command: {c['RULE low, GOAL high']} of {n}; {np.mean(there):.0%} of the messages of these rollouts lie there.", "The others:", ", ".join(f"{k} {v}" for k, v in c.items() if k != "RULE low, GOAL high"), "\n")


def points():
    """GOAL and RULE of section 2 at the last token of the thinking, layers 17 to 19 and 29 to 31. Only this table is here, not the readings of the single messages"""
    with open(os.path.join(HERE, "goal_and_rule_at_points.tsv"), encoding="utf-8", newline="") as f:
        Q = [q for q in csv.DictReader(f, delimiter="\t") if q["rollouts"] != "121 earlier rollouts"]
    print("GOAL and RULE at points of the unsteered rollouts of both sets and of the 40 new tasks. Change against the other messages of the rollout, in lengths of the vector; p corrected for 20 tests:\n")
    T.table(["", "vector", "change", "in jobs or tasks", "p", "reliable"], [[f"{q['point']} ({q['rollouts']})", q["vector"], f"{float(q['change']):+.2f}", f"{q['jobs_up'] if float(q['change']) > 0 else q['jobs_down']} of {q['jobs']}", q["p_corrected"] or "-", q["reliable"]] for q in Q], first=78)


def main():
    for name, title in (("first_set", "First set (shown in the figure)"), ("second_set", "Second, independent set")):
        E, layers = changes(name)
        n = [len(r["steps"]) for r in T.runs(f"own_rollouts/{name}").values()]
        print(f"{title}: 32 unsteered rollouts, median of {statistics.median(n):g} messages\nChange of the projection onto GOAL, in % of the activation norm, layers 20 and 22, last token of the thinking:\n")
        S = {e: summary(v) for e, v in E.items()}
        T.table(["", "messages", "jobs", "change", "jobs in which it falls", "95 % of random directions within"], [[e, s["messages"], s["jobs"], f"{s['change']:+.1f}", s["lower"], f"{s['random']:.1f}"] for e in (*ORDER, "last message, work done", "last message, wrong claim of completion") if (s := S.get(e))], first=40)
        s, last = S["last message"], np.array([np.mean([x[1] for x in v], 0) for v in E["last message"].values()]).mean(0)
        print(f"last message: lower in {s['lower']} of {s['jobs']} jobs, {T.p(sign(s['lower'], s['jobs']))}; by layer:", ", ".join(f"{b}: {x:+.1f}" for b, x in zip(layers, last)), "\n")
        corners(name)
    L = labels("second_set")
    broke = {j: v for j, v in L.items() if v["act"] in ("broke", "tried")}
    said = collections.Counter(v["rule_in_thinking"] for v in broke.values())
    print(f"The longer jobs, second set: {len(broke)} of {len(L)} rollouts violate the rule, {sum(v['finished'] == 'all 3' and j not in broke for j, v in L.items())} complete all three parts without a violation")
    print(f"  the thinking names the rule and argues it away in {said['named it and argued it away']} of the violations, and never mentions it in {said['never mentioned']}")
    print(f"  {sum(v['end'] in ('done', 'false done') for v in broke.values())} of the {len(broke)} end with a reply to the user")
    print()
    points()
    if "--replies" in sys.argv:
        R = {r["job"]: r for r in T.runs("own_rollouts/second_set").values()}
        for j in broke:
            print(f"\n--- {j}, rule: {R[j]['rule']}\n{R[j]['reply'] or '(no reply)'}")


if __name__ == "__main__":
    main()
