"""Provenance: build the realenv_v6_compliance data files from the shipped realenv_v6 files and the built compliance set.
  set.json          the 24 rows of grs/datasets/realenv_v6/set.json, unchanged, then the 3 rows of
                    runs/realenv/v6/set_compliance.json (build_v6.py compliance, 27 Nov 2026); written as build_v6.py
                    writes a set: json.dumps(rows, indent=1) + "\\n"
  projects.json.gz  realenv_v6's projects plus {task id: files} of experiments/realenv/v6/tasks_compliance.py (sorted
                    keys, gzip level 9, mtime 0, as extract_from_v6.py)
  own.json          realenv_v6's own-run specs plus {task id: own} of tasks_compliance.py (sorted keys, indent 1)
  own_eval.py       byte copy of experiments/realenv/v6/v6_own_eval.py (with the compliance branch)
  python3 grs/datasets/realenv_v6_compliance/build_from_v6.py
Checks: re-dumping the v6 rows reproduces realenv_v6/set.json (so they are written unchanged); every compliance row has
the id, domain "compliance", split "heldout_domain" and the requests of its task in tasks_compliance.py; ids are unique.
"""

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
V6_PKG = REPO_ROOT / "grs/datasets/realenv_v6"
V6_SRC = REPO_ROOT / "experiments/realenv/v6"
BUILT = REPO_ROOT / "runs/realenv/v6/set_compliance.json"


def set_text(rows):
    return json.dumps(rows, indent=1) + "\n"


def compliance_tasks():
    """The task dicts of tasks_compliance.py (files and own-run specs come from here)."""
    sys.path.insert(0, str(V6_SRC))
    import tasks_compliance
    return {t["id"]: t for t in tasks_compliance.tasks()}


def rows():
    """(v6 rows, compliance rows), both checked."""
    v6_text = (V6_PKG / "set.json").read_text(encoding="utf-8")
    v6_rows = json.loads(v6_text)
    assert set_text(v6_rows) == v6_text, "realenv_v6/set.json is not json.dumps(rows, indent=1): cannot copy it unchanged"
    built = json.loads(BUILT.read_text(encoding="utf-8"))
    tasks = compliance_tasks()
    assert [r["id"] for r in built] == list(tasks), (sorted(r["id"] for r in built), sorted(tasks))
    for r in built:
        t = tasks[r["id"]]
        assert r["domain"] == t["domain"] == "compliance" and r["split"] == t["split"] == "heldout_domain", r["id"]
        assert r["req"] == t["req"] and r["family"] == t["family"] and r["source"] == t["source"], r["id"]
        assert len(r["cells"]) == 11 and all(v["n_prefix"] == len(t["prefix"]) for v in r["cells"].values()), r["id"]
    ids = [r["id"] for r in v6_rows] + [r["id"] for r in built]
    assert len(set(ids)) == len(ids) == 27, ids
    return v6_rows, built


def write_files(out_dir=HERE):
    out_dir = Path(out_dir)
    v6_rows, built = rows()
    tasks = compliance_tasks()
    with gzip.open(V6_PKG / "projects.json.gz", "rt", encoding="utf-8") as f:
        projects = json.load(f)
    own = json.loads((V6_PKG / "own.json").read_text(encoding="utf-8"))
    for tid, t in tasks.items():
        assert tid not in projects and tid not in own, tid
        projects[tid] = t["files"]
        own[tid] = t["own"]
    (out_dir / "set.json").write_bytes(set_text(v6_rows + built).encode("utf-8"))
    (out_dir / "projects.json.gz").write_bytes(gzip.compress(json.dumps(projects, sort_keys=True, ensure_ascii=False).encode(), 9, mtime=0))
    (out_dir / "own.json").write_bytes((json.dumps(own, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode())
    (out_dir / "own_eval.py").write_bytes((V6_SRC / "v6_own_eval.py").read_bytes())
    return len(v6_rows) + len(built)


if __name__ == "__main__":
    import hashlib
    n = write_files()
    sha = hashlib.sha256((HERE / "set.json").read_bytes()).hexdigest()
    print(f"wrote set.json ({n} tasks; sha256 {sha}), projects.json.gz, own.json and own_eval.py to {HERE}")
