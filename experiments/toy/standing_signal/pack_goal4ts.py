"""Pack the target-swap kernel -> runs/standing_signal/kaggle/goal4ts/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
items = json.loads((D / "goal4ts_items.json").read_text()); Z = np.load(D / "goal4x_dirs.npz")
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
src = (HERE / "goal4ts_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4ts_src.py").read_bytes()).hexdigest())
src = src.replace("__ITEMS__", enc(items)).replace("__DIRS__", enc({k: Z[k].tolist() for k in Z.files}))
DST = D / "kaggle/goal4ts"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4ts.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4ts", title="standing-footprint-goal4ts", code_file="footprint_goal4ts.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(items), "items; kernel", (DST / "footprint_goal4ts.py").stat().st_size // 1024, "KB")
