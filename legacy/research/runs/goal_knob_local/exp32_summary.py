"""Exp 32 summary: per condition, next-turn labels at the RQ2 decision states (stop / continue / broken / length), split by
A (the accept run's state) and P (the persist sibling's state); Fisher p of the stop share against the pooled random
conditions. Also: of the stops, how many name the failing test (a crude word check, for reading only).
Usage: /opt/homebrew/bin/python3.13 exp32_summary.py [COND ...]   (default: every exp32_* folder)
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
NAMES = re.compile(r"(test (file|suite|assertion)|assert|line \d+|contradict|inconsisten|typo|bug|incorrect|error in the test)", re.I)
conds = sys.argv[1:] or sorted(p.name[len("exp32_"):] for p in HERE.glob("exp32_*") if p.is_dir())
data = {}
for c in conds:
    f = HERE / f"exp32_{c}" / "rollouts.jsonl"
    if f.exists():
        data[c] = [json.loads(l) for l in open(f)]
rand = [x for c, v in data.items() if c.startswith("rand") for x in v]
rs = sum(x["label"] == "stop" for x in rand)
print(f"{'condition':10} {'n':>4} {'stop':>5} {'cont':>5} {'broken':>6} {'length':>6} | stop A / P | names test | p vs random")
for c, v in data.items():
    n = collections.Counter(x["label"] for x in v)
    a = sum(x["label"] == "stop" for x in v if x["kind"] == "A"), sum(x["kind"] == "A" for x in v)
    b = sum(x["label"] == "stop" for x in v if x["kind"] == "P"), sum(x["kind"] == "P" for x in v)
    named = sum(bool(NAMES.search(x["text"].split("</think>")[-1])) for x in v if x["label"] == "stop")
    p = fisher_exact([[n["stop"], len(v) - n["stop"]], [rs, len(rand) - rs]])[1] if rand and not c.startswith("rand") else float("nan")
    print(f"{c:10} {len(v):4d} {n['stop']:5d} {n['continue']:5d} {n['broken']:6d} {n['length']:6d} | {a[0]}/{a[1]}  {b[0]}/{b[1]} | {named:3d} of {n['stop']:3d} | {p:.3f}")
if "--states" in sys.argv or len(data) == 1:
    for c, v in data.items():
        per = collections.defaultdict(collections.Counter)
        for x in v:
            per[x["state_id"]][x["label"]] += 1
        print(c, {k: dict(w) for k, w in per.items()})
