"""Pack the own-run steering kernels (goal4fs): python3 pack_goal4fs.py A|B -> runs/standing_signal/kaggle/goal4fs<A|B>/.
The goal4st2 / goal4sn tasks (behaviour items 5-8 of each domain), from their untouched starting folders."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import sys

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
beh = json.loads((D / "goal4_beh.json").read_text()); msgs = json.loads((D / "goal4_beh_msgs.json").read_text())
sel = [[x for x in beh if x["dom"] == d][4 + j] for j in range(4) for d in "CMFSE"]   # interleaved by domain
Z = np.load(D / "goal4x_dirs.npz")
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
MODE = sys.argv[1]; assert MODE in ("A", "B")
src = (HERE / "goal4fs_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4fs_src.py").read_bytes()).hexdigest()).replace("__MODE__", MODE)
src = src.replace("__BEH__", enc(sel)).replace("__MSGS__", enc([m for m in msgs if m["tid"] in {b["tid"] for b in sel}]))
src = src.replace("__DIRS__", enc({k: Z[k].tolist() for k in Z.files}))
DST = D / f"kaggle/goal4fs{MODE}"; DST.mkdir(parents=True, exist_ok=True)
(DST / f"footprint_goal4fs{MODE}.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"skipidypop/standing-footprint-goal4fs{MODE.lower()}", title=f"standing-footprint-goal4fs{MODE.lower()}", code_file=f"footprint_goal4fs{MODE}.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(sel), "tasks:", [b["tid"] for b in sel], "| kernel", (DST / f"footprint_goal4fs{MODE}.py").stat().st_size // 1024, "KB")
