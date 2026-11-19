"""Pack the footprint pilot kernel: embed runs/standing_signal/pilot_inputs.json into footprint_src.py.
  ../../runs/mlx_venv/bin/python pack_kernel.py
  ../../runs/mlx_venv/bin/python pack_kernel.py smoke|crossed|all
Writes runs/standing_signal/kaggle/<part>/{footprint_pilot.py, kernel-metadata.json}. Push (only after the user's yes):
  runs/kaggle_venv/bin/kaggle kernels push -p runs/standing_signal/kaggle/<part> --accelerator NvidiaTeslaT4
"""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DST0 = REPO / "runs/standing_signal/kaggle"

import sys
PART = sys.argv[1] if len(sys.argv) > 1 else "all"        # "smoke" = own + goalx runs, "crossed" = the 4 crossed runs
runs = json.loads((REPO / "runs/standing_signal/pilot_inputs.json").read_text())
if PART == "smoke":
    runs = [r for r in runs if r["kind"] in ("own", "goalx")]
elif PART == "crossed":
    runs = [r for r in runs if r["kind"] == "crossed"]
keep = ("key", "kind", "ids", "cuts", "full_order", "extra_cuts", "hub_specs", "action_q", "first_i", "alt", "probe_pos")
kinds = [r["kind"] for r in runs]
need = {"all": (4, 4, 4), "smoke": (4, 4, 0), "crossed": (0, 0, 4)}[PART]
assert (kinds.count("own"), kinds.count("goalx"), kinds.count("crossed")) == need, kinds
slim = [{k: r.get(k) for k in keep} for r in runs]
for r in slim:
    r["extra_cuts"] = r["extra_cuts"] or {}
    r["hub_specs"] = r["hub_specs"] or {}
blob = base64.b64encode(gzip.compress(json.dumps(slim).encode())).decode()
src = (HERE / "footprint_src.py").read_text()
assert src.count("__INPUTS__") == 1
DST = DST0 / PART
DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_pilot.py").write_text(src.replace("__INPUTS__", blob))
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"skipidypop/standing-footprint-{PART}", title=f"standing-footprint-{PART}", code_file="footprint_pilot.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(slim), "runs;", [r["key"] for r in slim], "; kernel", (DST / "footprint_pilot.py").stat().st_size // 1024, "KB")
