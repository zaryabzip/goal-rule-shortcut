"""Pack the behavioural necessity run (goal4ab) -> runs/standing_signal/kaggle/goal4ab/.
40 goal-met items (build_goal4m.py all8), interleaved by item and domain; items 1-4 also run untouched; target-swap pairs
from goal4nc_prep.json for the subspace fit and midpoints."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
beh = json.loads((D / "goal4m8_beh.json").read_text()); msgs = json.loads((D / "goal4m8_beh_msgs.json").read_text())
byd = {d: [b for b in beh if b["dom"] == d] for d in "CMFSE"}
sel = []
for j in (0, 4, 1, 5, 2, 6, 3, 7):                                        # interleave the new items (1-4) and the goal4sn items (5-8)
    for d in "CMFSE":
        b = dict(byd[d][j]); b["run_none"] = j < 4; sel.append(b)
prep = json.loads((D / "goal4nc_prep.json").read_text())
Z = np.load(D / "goal4x_dirs.npz")
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
src = (HERE / "goal4ab_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4ab_src.py").read_bytes()).hexdigest())
src = src.replace("__BEH__", enc(sel)).replace("__MSGS__", enc([m for m in msgs if m["tid"] in {b["tid"] for b in sel}]))
src = src.replace("__DIRS__", enc({k: Z[k].tolist() for k in Z.files}))
src = src.replace("__PAIRS__", enc(dict(pairs=prep["pairs"])))
DST = D / "kaggle/goal4ab"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4ab.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4ab", title="standing-footprint-goal4ab", code_file="footprint_goal4ab.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(sel), "tasks:", [b["tid"] for b in sel], "| kernel", (DST / "footprint_goal4ab.py").stat().st_size // 1024, "KB")
