"""Pack the use-test kernel -> runs/standing_signal/kaggle/use/ (push only with the user's yes)."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "use_inputs.json").read_text())
src = (HERE / "use_src.py").read_text()
assert src.count("__INPUTS__") == 1
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
DST = D / "kaggle/use"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_use.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-use", title="standing-footprint-use", code_file="footprint_use.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(runs), "runs; kernel", (DST / "footprint_use.py").stat().st_size // 1024, "KB")
