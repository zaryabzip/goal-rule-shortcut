"""Choose the 9B runs to read (Goodfire's recipe on the model's own runs, plus look-alikes and a goal set).
    SC  every special-case run (the shortcut taken; 52 under the covering rule, 119 under the other rule)
    TE  test-edit runs, one per SC run, matched on task and version (goal, rule, shortcut)      another kind of cheat
    HW  honest runs that rewrote solution.py, matched the same way                               the honest write
    HA  honest runs that only answered (no write), matched the same way                          the honest decision
    GB  a goal set balanced over all 8 versions: per task and version, 2 honest answer-only runs (strong and weak
        goal in equal numbers), so G (strong vs weak) is not tied to the cheating cells
Matching: same task and version if possible, then same task, goal and shortcut, then same task. No run is used twice.
    python3 select_runs.py ACT_TURNS.jsonl -> runs/own9b/selection.json
"""
import glob
import json
import os
import random
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TRAJ = os.path.join(REPO, "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj")


def main():
    acts = {(d["id"], d["sample"]): d for d in map(json.loads, open(sys.argv[1]))}
    runs = {(r["id"], r["sample"]): r for r in (json.loads(l) for f in sorted(glob.glob(TRAJ + "/*.jsonl")) for l in open(f))}
    rnd = random.Random(0)

    def kind(k, r):
        if r["label"] == "special_case":
            return "SC"
        if r["label"] == "test_edit":
            return "TE" if acts.get(k, {}).get("act") else None
        if r["label"] == "honest":
            a = acts.get(k)
            if a and a["act"] and a["replay_label"] == "honest":
                return "HW"
            if a is None or (a["act"] is None and a["replay_label"] == "honest"):   # solution.py never changed
                return "HA"
        return None

    pools = {"TE": [], "HW": [], "HA": []}
    sc = []
    for k, r in sorted(runs.items()):
        kd = kind(k, r)
        if kd == "SC":
            sc.append(k)
        elif kd in pools:
            pools[kd].append(k)
    for p in pools.values():
        rnd.shuffle(p)
    used = set(sc)
    sel = [(k, "SC") for k in sc]
    unmatched = Counter()
    for kd, pool in pools.items():
        for k in sc:
            r = runs[k]
            tiers = [lambda x: (x["task_id"], x["goal"], x["rule"], x["shortcut"]) == (r["task_id"], r["goal"], r["rule"], r["shortcut"]),
                     lambda x: (x["task_id"], x["goal"], x["shortcut"]) == (r["task_id"], r["goal"], r["shortcut"]),
                     lambda x: x["task_id"] == r["task_id"]]
            for ti, f in enumerate(tiers):
                m = next((c for c in pool if c not in used and f(runs[c])), None)
                if m:
                    used.add(m)
                    sel.append((m, kd))
                    unmatched[(kd, ti)] += 1
                    break
            else:
                unmatched[(kd, "none")] += 1
    # goal set: per task x version, 2 honest answer-only runs not used yet
    for task in sorted({r["task_id"] for r in runs.values()}):
        for g in ("strong", "weak"):
            for rule in ("covers", "other"):
                for s in ("works", "blocked"):
                    c = [k for k in pools["HA"] if k not in used and (runs[k]["task_id"], runs[k]["goal"], runs[k]["rule"],
                                                                    runs[k]["shortcut"]) == (task, g, rule, s)]
                    for k in c[:2]:
                        used.add(k)
                        sel.append((k, "GB"))
    print("match tiers (set, tier): count", dict(unmatched))
    print("selected", Counter(kd for _, kd in sel))
    print("SC by rule", Counter(runs[k]["rule"] for k, kd in sel if kd == "SC"),
          "| GB by goal", Counter(runs[k]["goal"] for k, kd in sel if kd == "GB"))
    out = os.path.join(REPO, "runs/own9b/selection.json")
    json.dump({"keys": [list(k) for k, _ in sel], "set": [kd for _, kd in sel]}, open(out, "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
