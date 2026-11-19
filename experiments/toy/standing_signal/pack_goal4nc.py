"""Pack the proof-of-use (necessity) kernel -> runs/standing_signal/kaggle/goal4nc/."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
enc = lambda o: base64.b64encode(gzip.compress(json.dumps(o).encode())).decode()
prep = json.loads((D / "goal4nc_prep.json").read_text()); Z = np.load(D / "goal4x_dirs.npz")
runs = json.loads((D / "sae4_inputs.json").read_text()); beh = json.loads((D / "goal4_beh.json").read_text())
order = {b["tid"]: b["order"] for b in beh}
sel = [r for r in runs if r["order"] == order[r["family"]]]                # the 50 transcripts of goal4s / goal4r
S = json.loads((D / "goal4s_out/goal4s.json").read_text())
assert sorted(r["key"] for r in sel) == sorted(S["items"]), "selection differs from goal4s"
src = (HERE / "goal4nc_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4nc_src.py").read_bytes()).hexdigest())
benc = lambda arr: base64.b64encode(gzip.compress(arr.tobytes())).decode()
names = [f"{n}_L{L}" for n in ("goalmet", "colmatch") for L in (18, 24, 30)]
UBarr = np.array([[prep["dirs"][h]["req"], prep["dirs"][h]["irr"]] for h in "CMFSE"], dtype=np.float16)   # [5, 2, 5, H]
src = src.replace("__PREP__", enc(dict(pairs=prep["pairs"]))).replace("__DIRS__", benc(np.stack([Z[k] for k in names]).astype(np.float32)))
src = src.replace("__UB__", benc(UBarr))
src = src.replace("__INPUTS__", enc(sel)).replace("__SEL__", json.dumps([r["key"] for r in sel]).replace('"', '\\"'))
DST = D / "kaggle/goal4nc"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4nc.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4nc", title="standing-footprint-goal4nc", code_file="footprint_goal4nc.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(prep["pairs"]), "pairs,", len(sel), "transcripts; kernel", (DST / "footprint_goal4nc.py").stat().st_size // 1024, "KB")
