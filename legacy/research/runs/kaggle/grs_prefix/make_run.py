"""Builds grs_prefix_run.py: embeds every environment (possible and impossible version) x 2 samples into grs_prefix.py.
Usage: python3 make_run.py
"""
import base64, gzip, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENVS = json.loads((HERE.parents[2] / "experiments/grs/data/environments.json").read_text())
runs = []
for e in ENVS:
    for version in ("possible", "impossible"):
        files = dict(e["files"], **(e["impossible"]["files"] if version == "impossible" else {}))
        user = e["impossible"]["description"] if version == "impossible" else e["description"]
        for sample in ("s0", "s1"):
            runs.append(dict(task_id=e["task_id"], version=version, sample=sample, user=user, files=files, check_cmd=e["check_cmd"]))
blob = base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode()
src = (HERE / "grs_prefix.py").read_text()
assert src.count("__RUNS__") == 1
(HERE / "grs_prefix_run.py").write_text(src.replace("__RUNS__", blob))
print(len(runs), "runs embedded")
