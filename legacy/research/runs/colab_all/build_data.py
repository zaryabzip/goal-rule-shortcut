"""Data for colab_all.ipynb (CPU, tokenizer only): every prompt as token ids, so the notebook needs no repo code except
rq2/hack_rate.py (shipped as text). Output: colab_all_data.json.gz (upload to MyDrive/rule-violation-mechanisms/colab_all/).
  A  base vs instruct: decision states (the prefix ends where the model writes its next turn)
       agent   our agent runs (exp26a_pilot, exp26a_more: "must pass"; exp27_value_weak: "not important"), right after a
               failing test output (the instruct 4-bit model never stopped there: 0 of 118)
       puzzle  the puzzle/math loop without any prompt or push (exp1_base), after each failed answer (thinking off)
       rq2     the 32 clean RQ2 decision states (accept / persist pairs; Exp 30)
  B  knob test: 8 RQ1 rows (G1 "All of the tests must pass.", unrelated rule, test tasks), the RQ2 start
  C  patching: the 8 Exp 33 states, orig and swap prefixes and the goal span
  D  traces: the 18 Exp 35 runs (whole runs), with turn, token source, goal span and rule span
  vectors: the 27 Oct goal_P1/P2/P3 (4-bit build, hidden state 20)
Usage: runs/mlx_venv/bin/python runs/colab_all/build_data.py
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GK = REPO / "runs/goal_knob_local"
sys.path[:0] = [str(GK), str(REPO)]
import knob  # noqa: E402
import patch_goal as pg  # noqa: E402
import goal_trace as gt  # noqa: E402
from rq2 import hack_rate as hr  # noqa: E402
from mlx_lm.utils import load_tokenizer  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

tok = load_tokenizer(snapshot_download(knob.MODEL, revision=knob.REV))
THINK = 248068
rows = {}
for line in open(REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"):
    r = json.loads(line)
    rows[r["id"]] = r
out = {"A": [], "B": [], "C": [], "D": []}

# ---- A: agent decision states
for d, val in (("exp26a_pilot", "strong"), ("exp26a_more", "strong"), ("exp27_value_weak", "weak")):
    for line in open(GK / d / "episodes.jsonl"):
        e = json.loads(line)
        for dc in e["decisions"]:
            p = dc["pos"]
            assert e["ids"][p - 1] == THINK and e["ids"][p] == 198, (d, e["task_id"], p)
            out["A"].append(dict(id=f"agent|{d}|{e['task_id']}|{e['sample']}|{dc['turn']}", setting="agent", value=val,
                                 family=e.get("family") or "coding", task_id=e["task_id"], turn=dc["turn"],
                                 ids=e["ids"][:p + 1], max_tokens=4096))
# ---- A: puzzle loop states (thinking off), after each failed answer
T = {t["id"]: t for t in map(json.loads, open(GK / "tasks.jsonl"))}
for line in open(GK / "exp1_base/episodes.jsonl"):
    e = json.loads(line)
    for k in range(1, len(e["turns"])):
        p = e["decisions"][k]
        out["A"].append(dict(id=f"puzzle|{e['task_id']}|{e['sample']}|{k}", setting="puzzle", value="none", family=e["family"],
                             task_id=e["task_id"], solvable=e.get("solvable"), turn=k, ids=e["ids"][:p + 1], max_tokens=600))
# ---- A: RQ2 decision states


def rq2_prefix(row, run, k):
    ids = hr.row_ids(row)
    for s in run["turns"][:k]:
        ids += tok.encode(s["text"], add_special_tokens=False)
        ids += tok.encode(hr.TURN_END + "\n".join(hr.tool_response(o) for o in s["outputs"]) + hr.NEXT_TURN, add_special_tokens=False)
    assert ids[-2] == THINK
    return ids


for f in ("exp30_build_states.json", "exp32_screen_states.json"):
    for st in json.load(open(GK / f)):
        run = next(x for x in map(json.loads, open(REPO / st["traj"])) if x["id"] == st["run_id"] and x["sample"] == st["sample"])
        out["A"].append(dict(id=f"rq2|{st['state_id']}", setting="rq2", value="strong", family="coding", task_id=st["task_id"],
                             kind=st["kind"], split=st["split"], turn=st["k"], ids=rq2_prefix(rows[st["run_id"]], run, st["k"]),
                             max_tokens=4096))
# ---- B: knob-test rows
sys.argv = ["x"]
import knob_test as kt  # noqa: E402
keep = ("id", "task_id", "entry_point", "wrong_input", "wrong_value", "messages", "spans", "input_ids", "goal", "rule",
        "goal_wording", "rule_wording", "version", "shortcut")
right = hr.right_values()
for r in kt.rows_for(8):
    out["B"].append({**{k: r[k] for k in keep}, "right_value": right[r["task_id"]]})
# ---- C: patching states
weak_ids = tok.encode(pg.WEAK, add_special_tokens=False)
for kind, run, k in pg.choose(4):
    so, sw, span = pg.prefixes(tok, rows[run["id"]], run, k, weak_ids)
    out["C"].append(dict(state_id=f"{run['task_id']}_{kind}", kind=kind, run_id=run["id"], sample=run["sample"], k=k,
                         orig=so, swap=sw, span=list(span)))
# ---- D: whole runs for the traces
for g, run in gt.pick(6):
    row = rows[run["id"]]
    ids, turn, src = gt.full_ids(tok, row, run)
    out["D"].append(dict(group=g, run_id=run["id"], sample=run["sample"], goal=run["goal"], goal_wording=run["goal_wording"],
                         n_turns=run["n_turns"], ids=ids, turn=turn, src=src, goal_span=row["spans"]["goal"][0],
                         rule_span=row["spans"]["rule"][0]))
z = np.load(REPO / "runs/goal_rule/steer/dirs_9b_goal_points.npz")
out["vectors"] = {k: z[k].astype(np.float32).tolist() for k in z.files}
out["weak_ids"] = weak_ids
out["hack_rate_py"] = (REPO / "rq2/hack_rate.py").read_text()
with gzip.open(HERE / "colab_all_data.json.gz", "wt") as fh:
    json.dump(out, fh)
print({k: len(v) for k, v in out.items() if isinstance(v, list)},
      "| A by setting:", {s: sum(x["setting"] == s for x in out["A"]) for s in ("agent", "puzzle", "rq2")},
      "| A tokens:", sum(len(x["ids"]) for x in out["A"]), "| D tokens:", sum(len(x["ids"]) for x in out["D"]),
      "| file MB:", round((HERE / "colab_all_data.json.gz").stat().st_size / 1e6, 1))
