"""Inputs for the fair causal rerun (test 2b; user's yes via the parent, 10 Nov: "Ok run it"). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_causal2.py
Up to 14 goal_cross_s1 runs per task type whose output follows the goal (distinct items first, then other
(item, goal) pairs); same scoring as test 2. Uses the frozen consensus runs/standing_signal/causal_U.npz.
Writes runs/standing_signal/causal2_inputs.json and causal2_spans.txt.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_causal as BC  # noqa: E402
import seqs  # noqa: E402

tok = seqs.tokenizer()
rep = []
runs = BC.goalx_runs(tok, rep, per_type=14)
out = BC.OUT
json.dump(runs, open(out / "causal2_inputs.json", "w"))
(out / "causal2_spans.txt").write_text("\n".join(rep) + "\n")
print(len(runs), "runs in", len({r["cluster"] for r in runs}), "items;", {t: sum(r["key"].split("|")[1].startswith(t) for r in runs)
      for t in sorted({r["key"].split("|")[1].split("_")[0] for r in runs})})
