"""Pack the SAE v3 kernel -> runs/standing_signal/kaggle/sae3/."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae3_inputs.json").read_text())
assert len(runs) == 288 and len({r["key"] for r in runs}) == 288
src = (HERE / "sae3_src.py").read_text()
assert src.count("__INPUTS__") == 1 and "__UGOAL__" not in src
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
DST = D / "kaggle/sae3"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_sae3.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-sae3", title="standing-footprint-sae3", code_file="footprint_sae3.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "transcripts; kernel", (DST / "footprint_sae3.py").stat().st_size // 1024, "KB")
