"""Embeds runs/kaggle/grs_inputs/ (from experiments/grs/build_pairs.py) into grs_extract.py -> grs_extract_run.py.
Usage: python3 make_run.py
"""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
INP = HERE.parent / "grs_inputs"
src = (HERE / "grs_extract.py").read_text()
assert src.count("__NPZ__") == 1 and src.count("__KEYS__") == 1
npz = base64.b64encode((INP / "grs_inputs.npz").read_bytes()).decode()
keys = base64.b64encode((INP / "grs_keys.json").read_bytes()).decode()
(HERE / "grs_extract_run.py").write_text(src.replace("__NPZ__", npz).replace("__KEYS__", keys))
print("embedded", len(npz) // 1024, "KB npz,", len(keys) // 1024, "KB keys")
