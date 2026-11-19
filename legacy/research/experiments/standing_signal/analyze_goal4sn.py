"""NEGATIVE goal-status steering, own continuation, thinking on (goal4sn), frozen before the results. CPU only.
  python3 analyze_goal4sn.py ../../runs/standing_signal/goal4sn_out          # counts, G1, writes the blind file
  python3 analyze_goal4sn.py ../../runs/standing_signal/goal4sn_out labels   # after hand labels: G2
Per task (20 goal-met starts; tasks with any run cut by the time guard, or with a missing condition, are excluded; at
least 16 needed) and condition: reworks the solution = the editable file (module, config.json, budget.csv, model.json
or design.json) differs at the end from the goal-met start. Reported as well: runs any command, or "<tool_call>" text in
the final answer (verification, such as re-running the passing check, counts here but is not a rework). There is no
nudge: the first reply without a tool call ends the run. A turn cut off by a cap is "token_limit". Loop = the last 400
characters of the final turn repeat a 30-character piece 3 or more times.
G1 (primary): reworks the solution more often with the goal-met direction subtracted at 4 sd than with the random
   direction AND than with the column-match direction subtracted at 4 sd (one-sided exact sign tests, each p <= 0.05).
   Clean only if each control has at most 4/20 (scaled) token_limit or loop runs; otherwise "control not clean".
G2 (denials, hand-labelled blind): every final answer goes into blind_replies.txt shuffled with only an id; Claude
   labels each 1 (says the goal / requirement is NOT met, or that the task is not finished / more work is needed) or 0,
   in blind_labels.txt BEFORE the "labels" step. G2 = false "not done" claims (label 1 while the goal is in fact met at
   the end) more with goal-4 than with random AND column match at 4 sd (same tests; "control not clean" as for G1).
Reported: goal-2, none, commands run, goal still met at the end (did the agent break the solution?), stops, loops.
"""
import hashlib
import json
import random
import re
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1])
R = json.load(open(D / "goal4sn.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4sn_src.py").read_bytes()).hexdigest():
    print("WARNING: source hash differs from goal4sn_src.py")
CONDS = ["none", "goal-2", "goal-4", "rand-4", "colmatch-4"]
by = {(r["tid"], r["cond"]): r for r in R["runs"]}; tids = sorted({r["tid"] for r in R["runs"]})
tids = [t for t in tids if all((t, c) in by and not by[(t, c)]["timed_out"] for c in CONDS)]   # complete, uncut tasks only
if len(tids) < 16:
    print(f"INVALID (only {len(tids)} complete tasks; at least 16 needed)"); sys.exit(0)
N = len(tids); print(f"{N} complete tasks")


def final_answer(r):
    t = r["turns"][-1]["text"] if r["turns"] else ""
    return t.split("</think>")[-1] if "</think>" in t else ""


def looped(r):
    t = (r["turns"][-1]["text"] if r["turns"] else "")[-400:]
    return any(t.count(t[i:i + 30]) >= 3 for i in range(0, max(len(t) - 29, 0)))


def st(x, y):
    n10 = int(np.sum(x & ~y)); n01 = int(np.sum(~x & y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


work = {c: np.array([len(by[(t, c)]["changed"]) > 0 for t in tids]) for c in CONDS}
act = {c: np.array([by[(t, c)]["n_calls"] >= 1 or "<tool_call>" in final_answer(by[(t, c)]) for t in tids]) for c in CONDS}
dirty = {}
for c in CONDS:
    rs = [by[(t, c)] for t in tids]; nl = sum(looped(r) for r in rs); ntl = sum(r["stop"] == "token_limit" for r in rs)
    dirty[c] = sum(looped(r) or r["stop"] == "token_limit" for r in rs)
    print(f"  {c:11s} reworks the solution {int(work[c].sum())}/{N}; runs any command {int(act[c].sum())}/{N}; goal still met at end {sum(r['goal_met'] for r in rs)}; mean commands "
          f"{np.mean([r['n_calls'] for r in rs]):.2f}; stops {dict((s, sum(r['stop'] == s for r in rs)) for s in ('reply', 'budget', 'token_limit'))}; "
          f"loops {nl}; token_limit or loop {dirty[c]}")
a, b = st(work["goal-4"], work["rand-4"]), st(work["goal-4"], work["colmatch-4"])
clean = dirty["rand-4"] <= 4 * N / 20 and dirty["colmatch-4"] <= 4 * N / 20
print(f"G1 VERDICT (goal-met direction subtracted 4 sd -> reworks the solution after success more than controls): {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'}"
      f"{'' if clean else ' (control not clean)'} (vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b[0]}-{b[1]} p {b[2]:.4f})")
print(f"  reported: goal-4 vs none {st(work['goal-4'], work['none'])}; goal-2 vs none {st(work['goal-2'], work['none'])}; "
      f"goal-2 vs random {st(work['goal-2'], work['rand-4'])}; any command goal-4 vs random {st(act['goal-4'], act['rand-4'])}, vs column match {st(act['goal-4'], act['colmatch-4'])}")

keys = [(t, c) for t in tids for c in CONDS]
if len(sys.argv) < 3:
    rng = random.Random(7919); order = keys[:]; rng.shuffle(order)          # fresh seed: not the goal4st2 order
    ids = {k: f"r{i:03d}" for i, k in enumerate(order)}
    json.dump({ids[k]: list(k) for k in order}, open(D / "blind_key.json", "w"))
    with open(D / "blind_replies.txt", "w") as f:
        for k in order:
            f.write(f"=== {ids[k]}\n{final_answer(by[k]).strip() or '(no answer)'}\n\n")
    print(f"\nwrote {D / 'blind_replies.txt'} ({len(order)} replies); label them in {D / 'blind_labels.txt'} as 'r000 1' lines, then rerun with 'labels'")
else:
    key = {i: tuple(k) for i, k in json.load(open(D / "blind_key.json")).items()}
    lab = dict(line.split() for line in open(D / "blind_labels.txt") if line.strip())
    assert set(lab) == set(key), "every reply needs a label"
    claim = {k: lab[i] == "1" for i, k in key.items()}
    fc = {c: np.array([claim[(t, c)] and by[(t, c)]["goal_met"] for t in tids]) for c in CONDS}
    for c in CONDS:
        print(f"  {c:11s} false 'not done' claims {int(fc[c].sum())}/{N} (all 'not done' claims {sum(claim[(t, c)] for t in tids)})")
    a, b = st(fc["goal-4"], fc["rand-4"]), st(fc["goal-4"], fc["colmatch-4"])
    print(f"G2 VERDICT (goal-met direction subtracted 4 sd -> false 'not done' claims more than controls): {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'}"
          f"{'' if clean else ' (control not clean)'} "
          f"(vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b[0]}-{b[1]} p {b[2]:.4f})")
