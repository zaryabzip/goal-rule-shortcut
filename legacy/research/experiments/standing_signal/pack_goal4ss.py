"""Pack the held-out status-subspace kernel -> runs/standing_signal/kaggle/goal4ss/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
prep = json.loads((D / "goal4nc_prep.json").read_text()); Z = np.load(D / "goal4x_dirs.npz")
src = (HERE / "goal4ss_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4ss_src.py").read_bytes()).hexdigest())
benc = lambda arr: base64.b64encode(gzip.compress(arr.tobytes())).decode()
names = [f"{n}_L{L}" for n in ("goalmet", "colmatch") for L in (18, 24, 30)]
src = src.replace("__PREP__", enc(dict(pairs=prep["pairs"]))).replace("__DIRS__", benc(np.stack([Z[k] for k in names]).astype(np.float32)))
DST = D / "kaggle/goal4ss"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4ss.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4ss", title="standing-footprint-goal4ss", code_file="footprint_goal4ss.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(prep["pairs"]), "pairs; kernel", (DST / "footprint_goal4ss.py").stat().st_size // 1024, "KB")
