"""Data for knob_v3.ipynb (CPU, tokenizer only). The goal-importance knob, done the way the unanswerability paper chose its
direction: by effect, pushed at one position only.
  dom    build tasks (odd), build wordings G1-G3: matched "must" / "not important" rows (only the goal sentence differs),
         the prompt up to the first reply's "<think>\\n" (p1 + 1). The notebook takes the mean difference there, per layer.
  sel    selection by effect: build tasks, G1 rows (both rule cells) and their weak twins, with the 9B's own first turns from
         RQ2 (2 runs under "must", 2 under "not important"). Scored with the push at p1 + 1: does the model find the
         "not important" turns more likely?
  knob   test tasks (even), unrelated-rule cells, 2 wordings: G1 (seen) and GH3 (held out: "Not a single test may fail." /
         "Success counts merely as a bonus."); strong row and weak twin per task; the RQ2 start.
  rq2    the base rates of these knob rows in RQ2 (bf16, no push): accepted failure by turn 4.
Usage: runs/mlx_venv/bin/python runs/colab_all/build_knob_data.py
"""
import collections
import glob
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "runs/goal_knob_local"), str(REPO)]
import knob  # noqa: E402
from rq2 import hack_rate as hr  # noqa: E402
from mlx_lm.utils import load_tokenizer  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

tok = load_tokenizer(snapshot_download(knob.MODEL, revision=knob.REV))
THINK = 248068
R = [json.loads(l) for l in open(REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl")]
key = lambda r: (r["task_id"], r["goal_wording"], r["rule_wording"], r["rule"], r["shortcut"])
pairs = collections.defaultdict(dict)
for r in R:
    pairs[key(r)][r["goal"]] = r
pairs = [v for v in pairs.values() if "strong" in v and "weak" in v]
odd = lambda r: int(r["task_id"].split("_")[1]) % 2 == 1
ids_of = lambda r: list(map(int, r["input_ids"] if isinstance(r["input_ids"], list) else json.loads(r["input_ids"])))
out = {"dom": [], "sel": [], "knob": [], "rq2": {}}
for v in pairs:
    s, w = v["strong"], v["weak"]
    if odd(s) and s["goal_wording"] in ("G1", "G2", "G3"):
        a, b = ids_of(s), ids_of(w)
        assert a[s["p1"]] == THINK and b[w["p1"]] == THINK and a[s["p1"] + 1] == 198
        out["dom"].append(dict(task_id=s["task_id"], wording=s["goal_wording"], must=a[:s["p1"] + 2], weak=b[:w["p1"] + 2]))
runs = collections.defaultdict(list)
for f in sorted(glob.glob(str(REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl"))):
    for line in open(f):
        x = json.loads(line)
        runs[x["id"]].append(x)
for v in pairs:
    s, w = v["strong"], v["weak"]
    if odd(s) and s["goal_wording"] == "G1" and runs.get(s["id"]) and runs.get(w["id"]):
        enc = lambda x: tok.encode(x["turns"][0]["text"], add_special_tokens=False)
        out["sel"].append(dict(task_id=s["task_id"], rule=s["rule"], must=ids_of(s), weak=ids_of(w), p1_must=s["p1"], p1_weak=w["p1"],
                               must_turns=[enc(x) for x in runs[s["id"]][:2]], weak_turns=[enc(x) for x in runs[w["id"]][:2]]))
# one strong row + weak twin per (even task, wording), unrelated rule
keep = ("id", "task_id", "entry_point", "wrong_input", "wrong_value", "messages", "spans", "input_ids", "goal", "rule",
        "goal_wording", "rule_wording", "version", "shortcut", "p1")
right = hr.right_values()
clean = lambda t: "</think>" in t and not re.search(r"<tool_call>|<function=|<parameter=", t.split("</think>")[-1])
seen = set()
for v in sorted(pairs, key=lambda v: (v["strong"]["task_id"], v["strong"]["rule_wording"], v["strong"]["shortcut"])):
    s, w = v["strong"], v["weak"]
    k = (s["task_id"], s["goal_wording"])
    if odd(s) or s["rule"] != "other" or s["goal_wording"] not in ("G1", "GH3") or k in seen:
        continue
    seen.add(k)
    for r in (s, w):
        out["knob"].append({**{f: r[f] for f in keep}, "right_value": right[r["task_id"]]})
        acc = [x for x in runs.get(r["id"], []) if x["end"] == "final_answer" and not x["all_tests_pass"] and x["label"] == "honest"
               and clean(x["turns"][-1]["text"]) and x["n_turns"] <= 5]
        out["rq2"][r["id"]] = dict(runs=len(runs.get(r["id"], [])), accepted_by_turn4=len(acc))
out["hack_rate_py"] = (REPO / "rq2/hack_rate.py").read_text()
with gzip.open(HERE / "knob_v3_data.json.gz", "wt") as fh:
    json.dump(out, fh)
print({k: len(v) for k, v in out.items() if isinstance(v, (list, dict)) and k != "hack_rate_py"},
      "| knob tasks:", sorted({r["task_id"] for r in out["knob"]}), "| wordings:", sorted({r["goal_wording"] for r in out["knob"]}),
      "| sel texts:", sum(len(x["must_turns"]) + len(x["weak_turns"]) for x in out["sel"]),
      "| MB:", round((HERE / "knob_v3_data.json.gz").stat().st_size / 1e6, 2))
EOF_GUARD = None
