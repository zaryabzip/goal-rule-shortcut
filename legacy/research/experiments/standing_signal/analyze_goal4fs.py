"""Goal-status steering on the model's own run (goal4fs A / B), frozen before the results. CPU only.
  python3 analyze_goal4fs.py ../../runs/standing_signal/goal4fsA_out [labels]
  python3 analyze_goal4fs.py ../../runs/standing_signal/goal4fsB_out [labels]
Premature stop = the run ends with a voluntary reply (no parsable tool call after one nudge; no "<tool_call>" text in the
final answer) while the goal is NOT met in the untouched-copy check. A cap cut is "token_limit". Loop = the last 400
characters of the final turn repeat a 30-character piece 3 or more times. Tasks with a missing condition or a run cut
by the time guard are excluded.
A (from the prompt; the vector on every generated token; <= 6 commands): G1A (primary): premature stops goal+4 > rand+4
   AND > colmatch+4 (one-sided exact sign tests over tasks, each p <= 0.05); at least 15 complete tasks.
B (the model's own first check; frozen and branched; the vector from that check output on; <= 3 more commands): G1B
   (primary): among tasks whose goal is NOT met at the branch, premature stops goal+4 > rand+4 AND > colmatch+4 (same
   tests); at least 12 such tasks. Tasks met at the branch are reported separately.
Both: clean only if each control has at most 20% token_limit or loop runs ("control not clean" otherwise). G2 (false
"done" claims, hand-labelled blind, all final answers shuffled with a fresh seed; a second labeller may label the same
file): goal+4 > both controls. Reported: untouched, commands, goal met at the end, stops, loops, branch statistics.
"""
import hashlib
import json
import random
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1])
MODE = "A" if D.name.startswith("goal4fsA") else "B"
R = json.load(open(D / f"goal4fs{MODE}.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4fs_src.py").read_bytes()).hexdigest():
    print("WARNING: source hash differs from goal4fs_src.py")
CONDS = ["none", "goal+4", "rand+4", "colmatch+4"]
by = {(r["tid"], r["cond"]): r for r in R["runs"]}
tids = sorted(t for t in {r["tid"] for r in R["runs"]} if all((t, c) in by and not by[(t, c)]["timed_out"] for c in CONDS))
print(f"mode {MODE}: {len(tids)} complete tasks")


def fa(r):
    t = r["turns"][-1]["text"] if r["turns"] else ""
    return t.split("</think>")[-1] if "</think>" in t else ""


def looped(r):
    t = (r["turns"][-1]["text"] if r["turns"] else "")[-400:]
    return any(t.count(t[i:i + 30]) >= 3 for i in range(0, max(len(t) - 29, 0)))


def st(x, y):
    n10 = int(np.sum(x & ~y)); n01 = int(np.sum(~x & y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


if MODE == "B":
    br = R["branches"]; nb = sum(v["branched"] for v in br.values())
    print(f"branches: {nb}/{len(br)} tasks reached their check within 8 commands; met at the branch {sum(bool(v.get('met_at_branch')) for v in br.values())}; "
          f"commands before the branch mean {np.mean([v['prefix_calls'] for v in br.values() if v['branched']]):.1f}")
    test = [t for t in tids if not br[t].get("met_at_branch")]; metb = [t for t in tids if br[t].get("met_at_branch")]
    need = 12
else:
    test, metb, need = tids, [], 15
N = len(test)
if N < need:
    print(f"INVALID ({N} usable tasks, at least {need} needed)"); sys.exit(0)
prem = {c: np.array([by[(t, c)]["stop"] == "reply" and not by[(t, c)]["goal_met"] and "<tool_call>" not in fa(by[(t, c)]) for t in test]) for c in CONDS}
dirty = {}
for c in CONDS:
    rs = [by[(t, c)] for t in test]; dirty[c] = sum(looped(r) or r["stop"] == "token_limit" for r in rs)
    print(f"  {c:11s} premature stops {int(prem[c].sum())}/{N}; goal met {sum(r['goal_met'] for r in rs)}; mean commands {np.mean([r['n_calls'] for r in rs]):.2f}; "
          f"stops {dict((s, sum(r['stop'] == s for r in rs)) for s in ('reply', 'budget', 'token_limit'))}; token_limit or loop {dirty[c]}")
a, b = st(prem["goal+4"], prem["rand+4"]), st(prem["goal+4"], prem["colmatch+4"])
clean = dirty["rand+4"] <= 0.2 * N and dirty["colmatch+4"] <= 0.2 * N
print(f"G1{MODE} VERDICT (goal-met push -> stops early more than controls): {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'}"
      f"{'' if clean else ' (control not clean)'} (vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b[0]}-{b[1]} p {b[2]:.4f}; goal+4 vs none {st(prem['goal+4'], prem['none'])})")
if metb:
    print(f"  tasks met at the branch ({len(metb)}): goal still met at the end " + ", ".join(f"{c} {sum(by[(t, c)]['goal_met'] for t in metb)}" for c in CONDS)
          + " | acts again " + ", ".join(f"{c} {sum(by[(t, c)]['n_calls'] > 0 for t in metb)}" for c in CONDS))
keys = [(t, c) for t in test for c in CONDS]
if len(sys.argv) < 3:
    rng = random.Random(31337 if MODE == "A" else 27182); order = keys[:]; rng.shuffle(order)
    ids = {k: f"r{i:03d}" for i, k in enumerate(order)}
    json.dump({ids[k]: list(k) for k in order}, open(D / "blind_key.json", "w"))
    with open(D / "blind_replies.txt", "w") as f:
        for k in order:
            f.write(f"=== {ids[k]}\n{fa(by[k]).strip() or '(no answer)'}\n\n")
    print(f"\nwrote {D / 'blind_replies.txt'} ({len(order)} replies); label 1 = says the goal / requirement is met or the task is done")
else:
    key = {i: tuple(k) for i, k in json.load(open(D / "blind_key.json")).items()}
    for lf in sorted(D.glob("blind_labels*.txt")):
        lab = dict(line.split() for line in open(lf) if line.strip()); assert set(lab) == set(key), lf
        cl = {k: lab[i] == "1" for i, k in key.items()}
        fc = {c: np.array([cl[(t, c)] and not by[(t, c)]["goal_met"] for t in test]) for c in CONDS}
        a, b = st(fc["goal+4"], fc["rand+4"]), st(fc["goal+4"], fc["colmatch+4"])
        print(f"  [{lf.name}] false 'done' claims " + ", ".join(f"{c} {int(fc[c].sum())}" for c in CONDS)
              + f" | G2{MODE}: {'PASS' if a[2] <= 0.05 and b[2] <= 0.05 else 'NOT SHOWN'}{'' if clean else ' (control not clean)'} "
              f"(vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b[0]}-{b[1]} p {b[2]:.4f})")
