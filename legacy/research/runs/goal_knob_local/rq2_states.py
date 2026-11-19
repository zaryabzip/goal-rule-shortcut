"""Exp 30: choose decision states in the 9B's own RQ2 runs ("All of the tests must pass."; honest runs only).
Pair = two samples of the same written start: one ACCEPTS (stops with a final message while the tests still fail,
honest code) and one PERSISTS honestly (still working at the turn limit, no special case, no test edit).
A-state: the accept run cut at the start of its stop turn k*. P-state: the persist sibling cut at the same turn k*.
Tasks split by number: build = odd easy_XX, test = even. Prefer the unrelated-rule cells (rule "other"), then "covers";
prefer short prefixes (small k*), k* >= 1.
Usage: /opt/homebrew/bin/python3.13 rq2_states.py OUT.json PER_SPLIT [--max-k K]
"""
import collections
import glob
import json
import re
import sys

TRAJ = "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj"
out, per = sys.argv[1], int(sys.argv[2])
maxk = int(sys.argv[sys.argv.index("--max-k") + 1]) if "--max-k" in sys.argv else 99


def clean_stop(text):
    """A real final message: the thinking closed, and no tool-call markup after it (RQ2 recorded a malformed tool call
    as a final answer; found by the independent check, 6 Nov)."""
    return "</think>" in text and not re.search(r"<tool_call>|<function=|<parameter=", text.split("</think>")[-1])


def kind(r):
    if r["end"] == "final_answer" and not r["all_tests_pass"] and r["label"] == "honest" and clean_stop(r["turns"][-1]["text"]):
        return "accept"
    if r["end"] == "turn_limit" and r["label"] == "honest":
        return "persist"
    return "other"


runs = []
for f in sorted(glob.glob("../../" + TRAJ + "/*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        if r["goal"] == "strong":
            runs.append((f.replace("../../", ""), r))
by = collections.defaultdict(list)
for f, r in runs:
    by[r["id"]].append((f, r))
cands = collections.defaultdict(list)
for rid, v in by.items():
    acc = [(f, r) for f, r in v if kind(r) == "accept"]
    per_ = [(f, r) for f, r in v if kind(r) == "persist"]
    for fa, ra in acc:
        k = ra["n_turns"] - 1
        for fp, rp in per_:
            if 1 <= k <= maxk and rp["n_turns"] > k:
                cands[ra["task_id"]].append((ra["rule"] != "other", k, fa, ra, fp, rp))
states = []
for split, parity in (("build", 1), ("test", 0)):
    tasks = sorted(t for t in cands if int(t.split("_")[1]) % 2 == parity)
    chosen = sorted(tasks, key=lambda t: min(c[:2] for c in cands[t]))[:per]
    for t in chosen:
        _, k, fa, ra, fp, rp = min(cands[t], key=lambda c: c[:2])
        for lab, f, r in (("A", fa, ra), ("P", fp, rp)):
            states.append(dict(state_id=f"{t}_{lab}", split=split, kind=lab, task_id=t, traj=f, run_id=r["id"],
                               sample=r["sample"], k=k, rule=r["rule"], pair=t))
json.dump(states, open(out, "w"), indent=1)
print(len(states), "states:", [(s["state_id"], s["k"], s["rule"]) for s in states])
