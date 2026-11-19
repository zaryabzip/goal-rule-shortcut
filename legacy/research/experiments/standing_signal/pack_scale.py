"""Pack the scale-up kernel: embed runs/standing_signal/scale_inputs.json into scale_src.py.
  ../../runs/mlx_venv/bin/python pack_scale.py   -> runs/standing_signal/kaggle/scale/
Push only after the user's yes: runs/kaggle_venv/bin/kaggle kernels push -p runs/standing_signal/kaggle/scale --accelerator NvidiaTeslaT4
"""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
import sys
NAME = sys.argv[1] if len(sys.argv) > 1 else "scale"           # "scale" (original set) or "hard" (hardened set)
runs = json.loads((REPO / f"runs/standing_signal/{NAME}_inputs.json").read_text())
assert len(runs) == {"ext": 220, "t5": 60, "t6": 96}.get(NAME, 80)
blob = base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode()
src = (HERE / "scale_src.py").read_text()
assert src.count("__INPUTS__") == 1
DST = REPO / f"runs/standing_signal/kaggle/{NAME}"
DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_scale.py").write_text(src.replace("__INPUTS__", blob))
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"skipidypop/standing-footprint-{NAME}", title=f"standing-footprint-{NAME}", code_file="footprint_scale.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "tasks; kernel", (DST / "footprint_scale.py").stat().st_size // 1024, "KB")
