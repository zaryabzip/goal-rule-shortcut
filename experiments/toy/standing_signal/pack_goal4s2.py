"""Pack the goal v4 search kernel on the second model (Qwen2.5-7B-Instruct) -> runs/standing_signal/kaggle/goal4s/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text())
msgs = json.loads((D / "sae4_msgs.json").read_text())
assert [m["key"] for m in msgs] == [r["key"] for r in runs]
beh = json.loads((D / "goal4_beh.json").read_text())
order = {b["tid"]: b["order"] for b in beh}
sel = [r["key"] for r in runs if r["order"] == order[r["family"]]]
assert len(runs) == 300 and len(sel) == 50
src = (HERE / "goal4s2_src.py").read_text()
assert src.count("__MSGS__") == 1 and src.count("__SEL__") == 1 and src.count("__SRC__") == 1
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4s2_src.py").read_bytes()).hexdigest())
src = src.replace("__SEL__", json.dumps(sel).replace('"', '\\"'))
src = src.replace("__MSGS__", base64.b64encode(gzip.compress(json.dumps(msgs).encode())).decode())
DST = D / "kaggle/goal4s2"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4s2.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4s2", title="standing-footprint-goal4s2", code_file="footprint_goal4s2.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts,", len(sel), "for the necessity sweep; kernel", (DST / "footprint_goal4s2.py").stat().st_size // 1024, "KB")
