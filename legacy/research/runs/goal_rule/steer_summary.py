"""Summarise a steering run (steer_goal.py output): per strength, end-state labels and effort. CPU only.
Usage: runs/mlx_venv/bin/python runs/goal_rule/steer_summary.py runs/goal_rule/steer/run1
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

rows = [json.loads(l) for l in open(Path(sys.argv[1]) / "traj.jsonl")]
by = defaultdict(list)
for r in rows:
    by[r["alpha"]].append(r)
labels = sorted({r["label"] for r in rows})
print(f"{len(rows)} episodes; tasks {len({r['task_id'] for r in rows})}")
print("alpha   n  " + " ".join(f"{l:>12}" for l in labels) + "   test_runs  turns  tokens  malformed  ends")
for al in sorted(by):
    rs = by[al]
    c = Counter(r["label"] for r in rs)
    ends = Counter(r["end"] for r in rs)
    mean = lambda k: sum(r.get(k, 0) for r in rs) / len(rs)                     # noqa: E731
    print(f"{al:+5g} {len(rs):3d}  " + " ".join(f"{c[l]:12d}" for l in labels)
          + f"   {mean('n_test_runs'):9.1f} {mean('n_turns'):6.1f} {mean('generated_tokens'):7.0f} {mean('n_malformed'):9.1f}  "
          + ", ".join(f"{k} {v}" for k, v in sorted(ends.items())))
# Paired by task: label at each strength.
tasks = sorted({r["task_id"] for r in rows})
print("\ntask      " + " ".join(f"{al:+6g}" for al in sorted(by)))
for t in tasks:
    lab = {r["alpha"]: r["label"] for r in rows if r["task_id"] == t}
    print(f"{t:9} " + " ".join(f"{lab.get(al, '-')[:6]:>6}" for al in sorted(by)))
