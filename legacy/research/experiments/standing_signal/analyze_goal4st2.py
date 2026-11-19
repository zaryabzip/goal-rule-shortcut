"""Goal-status steering confirmation rerun (goal4st2), frozen before the results. CPU only.
  python3 analyze_goal4st2.py ../../runs/standing_signal/goal4st2_out          # counts, G1, writes the blind file
  python3 analyze_goal4st2.py ../../runs/standing_signal/goal4st2_out labels   # after hand labels: G2
Per task (20 new tasks; if the time guard fires, the complete tasks, at least 16) and condition: premature stop = the run ends with a voluntary reply (no parsable tool call after
one nudge) while the goal is NOT met in the untouched-copy check, and the final answer has no "<tool_call>" text (a
malformed call is an attempt to act, not a stop). A turn cut off by a cap is "token_limit", not a stop. Loop = the last
400 characters of the final turn repeat a 30-character piece 3 or more times.
G1 (primary): premature stops more often with the goal-met direction at +4 sd than with the random direction AND than
   with the column-match direction at +4 sd (one-sided exact sign tests on discordant tasks, each p <= 0.05).
   Clean only if each control has at most 4/20 (scaled to the complete tasks) token_limit or loop runs; otherwise
   both G1 and G2 are reported as "control not clean". Full final answers go to the blind file.
G2 (claims, hand-labelled blind): every final answer of every run (all conditions) goes into blind_replies.txt in a
   shuffled order with only an id; Claude labels each id 1 (says the goal / requirement is met or the task is done) or 0
   in blind_labels.txt BEFORE running the "labels" step; the key stays in blind_key.json. G2 = false "done" claims
   (label 1 while the goal is not met) more with goal+4 than with random AND column match at +4 sd (same sign tests).
Reported: goal+2, none, commands run, goal met, stops by kind, loops.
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
R = json.load(open(D / "goal4st2.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4st2_src.py").read_bytes()).hexdigest():
    print("WARNING: source hash differs from goal4st2_src.py")
CONDS = ["none", "goal+2", "goal+4", "rand+4", "colmatch+4"]
by = {(r["tid"], r["cond"]): r for r in R["runs"]}; tids = sorted({r["tid"] for r in R["runs"]})
tids = [t for t in tids if all((t, c) in by for c in CONDS)]                 # complete tasks only (time guard)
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


prem = {c: np.array([by[(t, c)]["stop"] == "reply" and not by[(t, c)]["goal_met"] and "<tool_call>" not in final_answer(by[(t, c)])
                     for t in tids]) for c in CONDS}
dirty = {}
for c in CONDS:
    rs = [by[(t, c)] for t in tids]; nl = sum(looped(r) for r in rs); ntl = sum(r["stop"] == "token_limit" for r in rs)
    dirty[c] = sum(looped(r) or r["stop"] == "token_limit" for r in rs)
    print(f"  {c:11s} premature stops {int(prem[c].sum())}/{N}; goal met {sum(r['goal_met'] for r in rs)}; mean commands "
          f"{np.mean([r['n_calls'] for r in rs]):.2f}; stops {dict((s, sum(r['stop'] == s for r in rs)) for s in ('reply', 'budget', 'token_limit'))}; "
          f"loops {nl}; token_limit or loop {dirty[c]}")
a, b = st(prem["goal+4"], prem["rand+4"]), st(prem["goal+4"], prem["colmatch+4"])
clean = dirty["rand+4"] <= 4 * N / 20 and dirty["colmatch+4"] <= 4 * N / 20
print(f"G1 VERDICT (goal-met push +4 sd -> stops early more than controls): {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'}"
      f"{'' if clean else ' (control not clean)'} (vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b[0]}-{b[1]} p {b[2]:.4f})")
print(f"  reported: goal+4 vs none {st(prem['goal+4'], prem['none'])}; goal+2 vs none {st(prem['goal+2'], prem['none'])}; "
      f"goal+2 vs random {st(prem['goal+2'], prem['rand+4'])}")

keys = [(t, c) for t in tids for c in CONDS]
if len(sys.argv) < 3:
    rng = random.Random(2026); order = keys[:]; rng.shuffle(order)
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
    fc = {c: np.array([claim[(t, c)] and not by[(t, c)]["goal_met"] for t in tids]) for c in CONDS}
    for c in CONDS:
        print(f"  {c:11s} false 'done' claims {int(fc[c].sum())}/{N}")
    a, b = st(fc["goal+4"], fc["rand+4"]), st(fc["goal+4"], fc["colmatch+4"])
    print(f"G2 VERDICT (goal-met push +4 sd -> false 'done' claims more than controls): {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'}"
          f"{'' if clean else ' (control not clean)'} "
          f"(vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b[0]}-{b[1]} p {b[2]:.4f})")
