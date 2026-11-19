"""Pack the SAE v4 kernel -> runs/standing_signal/kaggle/sae4/."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text())
assert len(runs) == 300 and len({r["key"] for r in runs}) == 300
src = (HERE / "sae4_src.py").read_text()
assert src.count("__INPUTS__") == 1 and "__UGOAL__" not in src
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
DST = D / "kaggle/sae4"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_sae4.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-sae4", title="standing-footprint-sae4", code_file="footprint_sae4.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts; kernel", (DST / "footprint_sae4.py").stat().st_size // 1024, "KB")
