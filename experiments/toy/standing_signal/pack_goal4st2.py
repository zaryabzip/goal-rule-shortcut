"""Pack the goal-status steering confirmation rerun (goal4st2) -> runs/standing_signal/kaggle/goal4st2/.
20 NEW tasks: behaviour items 5-8 of each domain (goal4st used items 1-4)."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
beh = json.loads((D / "goal4_beh.json").read_text()); msgs = json.loads((D / "goal4_beh_msgs.json").read_text())
sel = [b for d in "CMFSE" for b in [x for x in beh if x["dom"] == d][4:8]]
Z = np.load(D / "goal4x_dirs.npz")
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
src = (HERE / "goal4st2_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4st2_src.py").read_bytes()).hexdigest())
src = src.replace("__BEH__", enc(sel)).replace("__MSGS__", enc([m for m in msgs if m["tid"] in {b["tid"] for b in sel}]))
src = src.replace("__DIRS__", enc({k: Z[k].tolist() for k in Z.files}))
DST = D / "kaggle/goal4st2"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4st2.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4st2", title="standing-footprint-goal4st2", code_file="footprint_goal4st2.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(sel), "tasks:", [b["tid"] for b in sel], "| kernel", (DST / "footprint_goal4st2.py").stat().st_size // 1024, "KB")
