"""Pack the retrieval-signal kernel -> runs/standing_signal/kaggle/goal4r/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text())
beh = json.loads((D / "goal4_beh.json").read_text())
order = {b["tid"]: b["order"] for b in beh}
sel = [r for r in runs if r["order"] == order[r["family"]]]
src = (HERE / "goal4r_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4r_src.py").read_bytes()).hexdigest())
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
heads = json.loads((D / "goal4h_heads.json").read_text())
heads = {h: {k: v for k, v in sets.items() if k in ("req_top128", "req_top512")} for h, sets in heads.items()}
src = src.replace("__HEADS__", base64.b64encode(gzip.compress(json.dumps(heads).encode())).decode())
src = src.replace("__SEL__", json.dumps([r["key"] for r in sel]).replace('"', '\\"'))
DST = D / "kaggle/goal4r"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4r.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4r", title="standing-footprint-goal4r", code_file="footprint_goal4r.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts,", len(sel), "scored; kernel", (DST / "footprint_goal4r.py").stat().st_size // 1024, "KB")
