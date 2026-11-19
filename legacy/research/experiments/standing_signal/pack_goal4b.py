"""Pack the goal v4 confirmation kernel (goal4b: other orders) -> runs/standing_signal/kaggle/goal4/."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text())
beh = json.loads((D / "goal4b_beh.json").read_text())
assert len(runs) == 300 and len({r["key"] for r in runs}) == 300 and len(beh) == 50
src = (HERE / "goal4_src.py").read_text()
assert src.count("__INPUTS__") == 1 and src.count("__BEH__") == 1 and src.count("__TODO__") == 1 and src.count("__SRC__") == 1
import sys
todo = sys.argv[1].split(",") if len(sys.argv) > 1 else [b["tid"] for b in beh]   # optional shard: task ids
assert set(todo) <= {b["tid"] for b in beh}
src = src.replace("__TODO__", json.dumps(todo).replace('"', '\\"'))
import hashlib
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4_src.py").read_bytes()).hexdigest())
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
src = src.replace("__BEH__", base64.b64encode(gzip.compress(json.dumps(beh).encode())).decode())
DST = D / "kaggle/goal4b"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4b.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4b", title="standing-footprint-goal4b", code_file="footprint_goal4b.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts,", len(beh), "behaviour items,", len(todo), "in this shard; kernel", (DST / "footprint_goal4b.py").stat().st_size // 1024, "KB")
