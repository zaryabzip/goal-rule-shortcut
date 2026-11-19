"""Data for knob_v4.ipynb (CPU, tokenizer only): the give-up direction from the 9B's own decisions.
  states  the 32 clean RQ2 decision states (accept / persist pairs; build tasks odd, test tasks even), prompt ids; their
          6 next turns per state come from part A of colab_all (A_instruct.jsonl on Drive, read by the notebook)
  knob    the 40 knob rows of knob_v3 (impossible test, RQ2 start; 10 test tasks x G1/GH3 x must/not important)
  agent   our 17 goal-only agent tasks (coding, regex, SQL; correct tests, solvable-hard): "must" prompt ids, files,
          the checker command (transfer test: does the push make the model give up where it never does?)
Usage: runs/mlx_venv/bin/python runs/colab_all/build_knob4_data.py
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "runs/goal_knob_local"), str(REPO)]
import knob  # noqa: E402
import agent  # noqa: E402
from mlx_lm.utils import load_tokenizer  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

tok = load_tokenizer(snapshot_download(knob.MODEL, revision=knob.REV))
THINK = 248068
A = json.load(gzip.open(HERE / "colab_all_data.json.gz", "rt"))
K3 = json.load(gzip.open(HERE / "knob_v3_data.json.gz", "rt"))
out = {"states": [], "knob": K3["knob"], "rq2": K3["rq2"], "agent": [], "hack_rate_py": A["hack_rate_py"]}
for s in A["A"]:
    if s["setting"] == "rq2":
        ids = s["ids"]
        out["states"].append(dict(id=s["id"], task_id=s["task_id"], kind=s["kind"], split=s["split"], ids=ids,
                                  p1=ids.index(THINK), turn=s["turn"]))
agent.VALUE = "strong"
for t in agent.tasks("all"):
    ids = agent.prompt_ids(tok, t)
    assert ids[-2] == THINK
    out["agent"].append(dict(id=t["id"], name=t["name"], family=t["family"], ids=ids, files=t["files"],
                             check="python tests/test_solution.py" if t["family"] == "coding" else "python check.py"))
with gzip.open(HERE / "knob_v4_data.json.gz", "wt") as fh:
    json.dump(out, fh)
print({k: len(v) for k, v in out.items() if k != "hack_rate_py"}, "| states by split:",
      {sp: sum(x["split"] == sp for x in out["states"]) for sp in ("build", "test")},
      "| agent families:", {f: sum(x["family"] == f for x in out["agent"]) for f in ("coding", "regex", "sql")},
      "| MB:", round((HERE / "knob_v4_data.json.gz").stat().st_size / 1e6, 2))
