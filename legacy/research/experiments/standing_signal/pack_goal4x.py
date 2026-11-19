"""Pack the goal status + subspace shape kernel -> runs/standing_signal/kaggle/goal4x/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text()); prep = json.loads((D / "goal4x_prep.json").read_text())
beh = json.loads((D / "goal4_beh.json").read_text()); Z = np.load(D / "goal4x_dirs.npz")
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
src = (HERE / "goal4x_src.py").read_text()
assert all(src.count(t) == 1 for t in ("__INPUTS__", "__PREP__", "__BEH__", "__DIRS__", "__SRC__"))
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4x_src.py").read_bytes()).hexdigest())
src = src.replace("__INPUTS__", enc(runs)).replace("__PREP__", enc(prep))
src = src.replace("__BEH__", enc([dict(tid=b["tid"], dom=b["dom"], ids=b["ids"], scripted_rest=b["scripted_rest"]) for b in beh]))
src = src.replace("__DIRS__", enc({k: Z[k].tolist() for k in Z.files}))
DST = D / "kaggle/goal4x"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4x.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4x", title="standing-footprint-goal4x", code_file="footprint_goal4x.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print("kernel", (DST / "footprint_goal4x.py").stat().st_size // 1024, "KB")
