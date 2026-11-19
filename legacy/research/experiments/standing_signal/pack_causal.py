"""Pack test 2's kernel: embed causal_inputs.json and causal_U.npz into causal_src.py -> runs/standing_signal/kaggle/causal/
Push only with the user's yes: runs/kaggle_venv/bin/kaggle kernels push -p runs/standing_signal/kaggle/causal --accelerator NvidiaTeslaT4
"""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
D = REPO / "runs/standing_signal"
import sys
NAME = sys.argv[1] if len(sys.argv) > 1 else "causal"
runs = json.loads((D / f"{NAME}_inputs.json").read_text())
src = (HERE / f"{NAME}_src.py").read_text()
assert src.count("__INPUTS__") == 1 and src.count("__UVECS__") == 1
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
src = src.replace("__UVECS__", base64.b64encode((D / "causal_U.npz").read_bytes()).decode())
DST = D / f"kaggle/{NAME}"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_causal.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"skipidypop/standing-footprint-{NAME}", title=f"standing-footprint-{NAME}", code_file="footprint_causal.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "runs; kernel", (DST / "footprint_causal.py").stat().st_size // 1024, "KB")
