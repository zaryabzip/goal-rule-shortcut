"""Pack the SAE kernel: the 96 test-6 transcripts + the test-6 goal consensus at L18 (rank-matched, all 48 goal
transcripts, sinks dropped) -> runs/standing_signal/kaggle/sae/. Push only with the user's yes."""
import base64
import glob
import gzip
import io
import json
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "t6_inputs.json").read_text())
for r in runs:
    r["user_start"] = r["cuts"]["goal"][0][0]
J = json.load(open(D / "t6_out/scale.json")); Z = {}
for f in sorted(glob.glob(str(D / "t6_out/scale_*.npz"))):
    z = np.load(f); Z.update({k: z[k] for k in z.files})
rows = []
for r in J["results"]:
    if not r["key"].endswith("|G"):
        continue
    lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32); fn = Z[f"{r['key']}|goal|fn"].astype(np.float32)
    sp = hn[18, lo:hi] < 10 * np.median(hn[18])
    if np.max(fn[18, lo:hi][sp]) > 10 * np.median(hn[18]):
        continue
    v = Z[f"{r['key']}|goal|L18|V"].astype(np.float64)[:8]
    rows.append(np.linalg.qr(v.T)[0].T / sqrt(8))
U18 = np.linalg.svd(np.vstack(rows) / sqrt(len(rows)), full_matrices=False)[2][:5].astype(np.float32)
buf = io.BytesIO(); np.savez(buf, U18=U18)
src = (HERE / "sae_src.py").read_text()
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
src = src.replace("__UGOAL__", base64.b64encode(buf.getvalue()).decode())
DST = D / "kaggle/sae"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_sae.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-sae", title="standing-footprint-sae", code_file="footprint_sae.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts; consensus from", len(rows), "goal transcripts; kernel", (DST / "footprint_sae.py").stat().st_size // 1024, "KB")
