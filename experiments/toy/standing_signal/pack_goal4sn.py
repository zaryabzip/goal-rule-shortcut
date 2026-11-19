"""Pack the NEGATIVE goal-status steering run (goal4sn) -> runs/standing_signal/kaggle/goal4sn/.
20 goal-met items (build_goal4m.py: the goal4st2 tasks from their last, goal-met check)."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
beh = json.loads((D / "goal4m_beh.json").read_text()); msgs = json.loads((D / "goal4m_beh_msgs.json").read_text())
sel = beh
Z = np.load(D / "goal4x_dirs.npz")
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
src = (HERE / "goal4sn_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4sn_src.py").read_bytes()).hexdigest())
src = src.replace("__BEH__", enc(sel)).replace("__MSGS__", enc([m for m in msgs if m["tid"] in {b["tid"] for b in sel}]))
src = src.replace("__DIRS__", enc({k: Z[k].tolist() for k in Z.files}))
DST = D / "kaggle/goal4sn"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4sn.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4sn", title="standing-footprint-goal4sn", code_file="footprint_goal4sn.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(sel), "tasks:", [b["tid"] for b in sel], "| kernel", (DST / "footprint_goal4sn.py").stat().st_size // 1024, "KB")
