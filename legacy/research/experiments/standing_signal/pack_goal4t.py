"""Pack the retrieval-trigger kernel -> runs/standing_signal/kaggle/goal4t/."""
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
src = (HERE / "goal4t_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4t_src.py").read_bytes()).hexdigest())
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
Hh = json.loads((D / "goal4h_heads.json").read_text())
cons = sorted(set.intersection(*[set(map(tuple, Hh[d]["req_top32"])) for d in "CMFSE"]))
print(len(cons), "consistent heads:", cons)
src = src.replace("__HEADS__", json.dumps([list(x) for x in cons]).replace('"', '\\"'))
src = src.replace("__SEL__", json.dumps([r["key"] for r in sel]).replace('"', '\\"'))
DST = D / "kaggle/goal4t"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4t.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4t", title="standing-footprint-goal4t", code_file="footprint_goal4t.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts,", len(sel), "scored; kernel", (DST / "footprint_goal4t.py").stat().st_size // 1024, "KB")
