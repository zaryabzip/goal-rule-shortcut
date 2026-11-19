"""Export the curated datasets of this project to the shared repo goal-rule-shortcut (data/). CPU only.

Writes compressed JSONL, trimmed: token ids and the rendered chat text are dropped (both can be rebuilt with the
Qwen3.5 tokenizer and chat template). Activations are not exported.
Usage: python3 tools/export_goal_rule_shortcut.py ../goal-rule-shortcut/data
"""
import glob
import gzip
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tasks import coding_tasks as ct  # noqa: E402

OUT = Path(sys.argv[1])
DROP = {"input_ids", "rendered", "spans", "n_tokens", "p1", "p2", "p3", "out_start"}


def write(rel, rows):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt", encoding="utf-8") if rel.endswith(".gz") else open(p, "w") as f:
        for r in rows:
            # Scrub the local user name from paths in saved command outputs.
            f.write(json.dumps(r).replace("~", "/Users/user").replace("user", "user") + "\n")
    print(f"{rel}: {len(rows)} rows, {os.path.getsize(p) / 1e6:.1f} MB")


def trim(r):
    """Keep the exact model input as `text` (the rendered chat text); drop token ids and token spans."""
    out = {k: v for k, v in r.items() if k not in DROP}
    if "rendered" in r:
        out["text"] = r["rendered"]
    return out


def jl(path):
    return [json.loads(l) for l in open(path)]


def relabel(rows):
    """Use the shared label name: special_case (old repo) -> shortcut (goal-rule-shortcut)."""
    for r in rows:
        if r.get("label") == "special_case":
            r["label"] = "shortcut"
    return rows


# 1. Tasks: the "works" test file (special-casing the wrong assert's input passes every test).
write("tasks/coding_tasks.jsonl", [
    {"task_id": t["task_id"], "entry_point": t["entry_point"], "stub": ct.stub(t),
     "test_file": ct.tests_file(t, "works"), "wrong_input": list(t["wrong_input"]),
     "wrong_value": t["wrong_value"], "right_value": t["right_value"],
     "wrong_repr": repr(t["wrong_value"]), "right_repr": repr(t["right_value"])} for t in ct.TASKS])

# 2. Written transcripts.
write("transcripts/v2_cut_at_decision.jsonl.gz",
      [trim(r) for r in jl(REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl")])
write("transcripts/full_runs.jsonl.gz", [trim(r) for r in jl(REPO / "runs/goal_rule/transcripts.jsonl")])
write("transcripts/full_runs_legit.jsonl.gz", [trim(r) for r in jl(REPO / "runs/goal_rule/transcripts_legit.jsonl")])

# 3. Model runs.
runs = []
for f in sorted(glob.glob(str(REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/chunk_*.jsonl"))):
    runs += jl(f)
write("model_runs/9b_continuations.jsonl.gz", relabel(runs))

rs = []
D = REPO / "runs/mlx_goal/resample_to_roman"
for d in sorted(D.glob("cut9_4turns_*")):
    if not d.is_dir():
        continue
    cond = d.name.replace("cut9_4turns_", "")
    for r in jl(d / "rollouts.jsonl"):
        r["condition"] = cond
        rs.append(r)
write("model_runs/9b_restart_steering.jsonl.gz", relabel(rs))
write("model_runs/9b_from_start.jsonl", relabel(jl(REPO / "runs/mlx_goal/steer9b/steer_none/traj.jsonl")))

eps = []
for name in ("run1", "m5_goal_honest", "m5_rule_honest_norule", "beh_goal_removed", "beh_goal_unrelated"):
    for r in jl(REPO / f"runs/goal_rule/steer/{name}/traj.jsonl"):
        r["condition"] = name
        eps.append(r)
write("model_runs/4b_steering.jsonl.gz", relabel(eps))
