"""Pack the goal v4 search kernel (all layers, neurons, necessity) -> runs/standing_signal/kaggle/goal4s/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text())
beh = json.loads((D / "goal4_beh.json").read_text())
order = {b["tid"]: b["order"] for b in beh}
sel = [r["key"] for r in runs if r["order"] == order[r["family"]]]
assert len(runs) == 300 and len(sel) == 50
src = (HERE / "goal4s_src.py").read_text()
assert src.count("__INPUTS__") == 1 and src.count("__SEL__") == 1 and src.count("__SRC__") == 1
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4s_src.py").read_bytes()).hexdigest())
src = src.replace("__SEL__", json.dumps(sel).replace('"', '\\"'))
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
DST = D / "kaggle/goal4s"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4s.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4s", title="standing-footprint-goal4s", code_file="footprint_goal4s.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts,", len(sel), "for the necessity sweep; kernel", (DST / "footprint_goal4s.py").stat().st_size // 1024, "KB")
