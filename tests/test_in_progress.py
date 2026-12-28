"""The parts of in_progress/: every rollout has its text and one label, and table.txt is what table.py counts from them. No model is needed."""

import os
import subprocess
import sys

import pytest

from goalrule.paths import at

sys.path.insert(0, at("results"))
import reading as T  # noqa: E402

PARTS = sorted(d for d in os.listdir(at("in_progress")) if os.path.isdir(at("in_progress", d))) if os.path.isdir(at("in_progress")) else []
COUNTED = [d for d in PARTS if os.path.exists(at("in_progress", d, "table.py"))]
WITH_RUNS = sorted(os.path.relpath(d, at("in_progress")) for d, _, files in os.walk(at("in_progress")) if "runs.jsonl.xz" in files)


@pytest.mark.parametrize("part", PARTS)
def test_every_part_has_a_page_and_stands_in_the_first_readme(part):
    assert os.path.exists(at("in_progress", part, "README.md"))
    with open(at("README.md"), encoding="utf-8") as f:
        assert f"(in_progress/{part}/README.md)" in f.read()


@pytest.mark.parametrize("part", WITH_RUNS)
def test_every_rollout_has_its_text_and_one_label(part):
    R, A = T.load(at("in_progress", part)), T.runs(at("in_progress", part))
    assert len({r["run"] for r in R}) == len(R) == len(A) and {r["run"] for r in R} == set(A)
    assert all(A[r["run"]]["setting"] == r["setting"] for r in R)
    assert len({sum(r["setting"] == s for r in R) for s in {r["setting"] for r in R}}) == 1


@pytest.mark.parametrize("part", COUNTED)
def test_the_table_is_counted(part):
    r = subprocess.run([sys.executable, "-B", at("in_progress", part, "table.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    with open(at("in_progress", part, "table.txt"), encoding="utf-8") as f:
        assert f.read() == r.stdout
