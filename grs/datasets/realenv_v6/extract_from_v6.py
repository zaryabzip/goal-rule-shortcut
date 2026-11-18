"""Provenance: regenerate projects.json.gz and own.json from the data embedded in the v6b Colab notebook
(experiments/realenv/v6/colab/realenv_v6.ipynb, cell 2: DATA_B64 = base64 of gzipped JSON with keys set, projects, own,
old_dirs, old_dirs_sha, analysis_src, own_eval_src, bash_tool, runner_hash, set_sha). set.json is a byte copy of the
research repo's runs/realenv/v6/set.json (its sha256 is the notebook's set_sha) and own_eval.py a byte copy of
experiments/realenv/v6/v6_own_eval.py, so neither is written here.
  python3 grs/datasets/realenv_v6/extract_from_v6.py [path/to/realenv_v6.ipynb]
Without a path the notebook is looked for in this repo, then in ../rule-violation-mechanisms.
"""

import base64
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
NOTEBOOK = "experiments/realenv/v6/colab/realenv_v6.ipynb"


def default_notebook():
    for root in (REPO_ROOT, REPO_ROOT.parent / "rule-violation-mechanisms"):
        if (root / NOTEBOOK).is_file():
            return root / NOTEBOOK
    raise FileNotFoundError(f"{NOTEBOOK} not found in this repo or in ../rule-violation-mechanisms; pass its path")


def notebook_data(path):
    """The decoded DATA_B64 dict of the v6b notebook."""
    cells = json.loads(Path(path).read_text())["cells"]
    for cell in cells:
        first = "".join(cell["source"]).split("\n", 1)[0]
        if first.startswith("DATA_B64 = "):
            return json.loads(gzip.decompress(base64.b64decode(json.loads(first[len("DATA_B64 = "):]))))
    raise ValueError(f"{path}: no DATA_B64 cell")


def projects_bytes(data):
    """Uncompressed projects.json content (sorted keys, so the bytes are reproducible)."""
    return json.dumps(data["projects"], sort_keys=True, ensure_ascii=False).encode()


def own_bytes(data):
    return (json.dumps(data["own"], sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()


def write_files(path, out_dir=HERE):
    data = notebook_data(path)
    out_dir = Path(out_dir)
    (out_dir / "projects.json.gz").write_bytes(gzip.compress(projects_bytes(data), 9, mtime=0))
    (out_dir / "own.json").write_bytes(own_bytes(data))
    return data


if __name__ == "__main__":
    nb = Path(sys.argv[1]) if len(sys.argv) > 1 else default_notebook()
    d = write_files(nb)
    print(f"wrote projects.json.gz ({len(d['projects'])} tasks) and own.json from {nb.name}; set_sha {d['set_sha'][:16]}")
