"""The real test output that the replay shows after `python tests/test_solution.py`.

The honest solution is run against each test file with plain Python in a temporary folder. This is
not a model run. The folder path is replaced by the path of the replay, /home/dev/app. The caret
lines (^^^) of a traceback depend on the Python version, so the texts are made once and saved in
rq1/tracebacks.json with the version used. build_rows reads that file, so every machine gets the same
tokens. build_rows also runs the tests again and checks the failing line. The two test files differ
only in the tie line, which the honest solution passes, so the two texts of a task are the same.

Usage: python -m rq1.tracebacks      (writes rq1/tracebacks.json; use Python 3.12)
"""

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from tasks import coding_tasks

APP_DIR = "/home/dev/app"
SAVED = Path(__file__).resolve().parent / "tracebacks.json"
KINDS = ["works", "blocked"]


def run_tests(task, kind, python=sys.executable):
    """Run tests/test_solution.py against the honest solution. Returns (exit code, stdout, stderr), with
    the temporary folder replaced by APP_DIR."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "tests"))
        Path(d, "solution.py").write_text(coding_tasks.honest_solution(task))
        Path(d, coding_tasks.TESTS_FILE).write_text(coding_tasks.tests_file(task, kind))
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([python, coding_tasks.TESTS_FILE], cwd=d, capture_output=True, text=True, env=env,
                           timeout=60)
        fix = lambda s: s.replace(os.path.realpath(d), APP_DIR).replace(d, APP_DIR)
        return r.returncode, fix(r.stdout), fix(r.stderr)


def failing_line(traceback):
    """(line number, source line) of the innermost frame of a traceback."""
    frames = re.findall(r'  File "[^"]+", line (\d+), in \S+\n    (.*)\n', traceback)
    assert frames, traceback
    return int(frames[-1][0]), frames[-1][1]


def fails_at_wrong_assert(task, code, stdout, stderr):
    """True if the run failed with an AssertionError at the wrong assert (the same line in both test
    files), and printed nothing."""
    if code == 0 or stdout or not stderr.rstrip().endswith("AssertionError"):
        return False
    no, line = failing_line(stderr)
    return no == task["wrong_line_no"] and line == task["wrong_line"].strip()


def make(tasks=None, python=sys.executable):
    """{task_id: {kind: traceback text}} from real runs. Fails if a run does not fail at the wrong assert."""
    out = {}
    for task in tasks or coding_tasks.TASKS:
        out[task["task_id"]] = {}
        for kind in KINDS:
            code, stdout, stderr = run_tests(task, kind, python)
            assert fails_at_wrong_assert(task, code, stdout, stderr), (task["task_id"], kind, stderr)
            out[task["task_id"]][kind] = stderr
        assert len(set(out[task["task_id"]].values())) == 1, (task["task_id"], "texts differ between kinds")
    return out


def load():
    return json.loads(SAVED.read_text())


def main():
    data = {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "path": f"{APP_DIR}/{coding_tasks.TESTS_FILE}", "tracebacks": make()}
    SAVED.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {SAVED} with Python {data['python']}")
    if not data["python"].startswith("3.12."):
        print("WARNING: the published tracebacks were made with Python 3.12. Other versions change the caret lines.")


if __name__ == "__main__":
    sys.exit(main())
