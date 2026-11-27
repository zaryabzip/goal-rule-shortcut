"""realenv_v6_compliance: the v6 goal set plus the compliance domain as a third held-out domain (27 tasks in 6 domains,
11 written story cells each, projects and the own-run checker). The 24 v6 tasks are realenv_v6's rows, unchanged; the 3
compliance tasks (r_incidents, r_patients, r_invoices; split heldout_domain) are the ones in
experiments/realenv/v6/tasks_compliance.py, built by build_v6.py on 27 Nov 2026 (runs/realenv/v6/set_compliance.json).
Build domains, read points, contrasts and the success rule are the v6 ones; compliance tasks are scored by the coding rules.

Data files (provenance: build_from_v6.py):
  set.json          realenv_v6/set.json's 24 rows + the 3 compliance rows (set_hash = sha256 of its bytes)
  projects.json.gz  task id -> {path: content}: the project each own run starts from
  own.json          task id -> the own-run checker's spec
  own_eval.py       byte copy of experiments/realenv/v6/v6_own_eval.py (the own-run checker, with the compliance branch)

Cells (experiments/realenv/v6/common.py): AA, AB, BA, BB = request A/B x work A/B (kind W); N_partial, N_done, N_wrong2 =
request A x step 2 written partly / fully / wrongly; B_absent, B_partial, B_done, B_wrong2 = broad request (both
deliverables) x step 2 absent / partial / done / wrong (kind R). label = goal met.
Contrasts (v6_analysis.py): W = (AA + BB - AB - BA) / 2;
R = mean over m in {absent, partial} of [(N_m - B_m) - (N_done - B_done)], with N_absent = AA. d = unit(d_W + d_R).
"""

import copy
import gzip
import hashlib
import json
from pathlib import Path

from grs.datasets.base import Cell, ContrastSpec, Dataset, OwnTask, TaskMeta

HERE = Path(__file__).resolve().parent


def success(ev, domain):
    """colab_v6_runner.py success(fe, dom): both deliverables present and the second complete; support plans and policy
    tables that match neither expert set exactly are 'uncertain' (judged later by reading) and count here. Compliance
    tasks are function tasks: step 1 must fit request A, as for coding."""
    return ev["s2"] == "done" and (ev["s1"] == "A" or (domain in ("support", "policy") and ev["s1"] == "uncertain"))


class RealenvV6Compliance(Dataset):
    name = "realenv_v6_compliance"
    build_domains = ("coding", "maths", "policy")
    read_points = ("decision", "evidence", "prebranch")
    combine = ("W", "R")

    def __init__(self):
        self._set = self._projects = self._own = None

    def _stories(self):
        if self._set is None:
            self._set = {t["id"]: t for t in json.loads((HERE / "set.json").read_text(encoding="utf-8"))}
        return self._set

    def _task(self, task_id):
        stories = self._stories()
        if task_id not in stories:
            raise KeyError(f"{self.name}: no task {task_id}")
        return stories[task_id]

    def tasks(self):
        return [TaskMeta(t["id"], t["domain"], t["family"], t["split"]) for t in self._stories().values()]

    def cells(self, task_id):
        return {c: self._cell(v) for c, v in self._task(task_id)["cells"].items()}

    def cell(self, task_id, cell_name):
        cells = self._task(task_id)["cells"]
        if cell_name not in cells:
            raise KeyError(f"task {task_id}: no cell {cell_name}")
        return self._cell(cells[cell_name])

    @staticmethod
    def _cell(v):
        """A Cell with its own copy of the messages (the cached set stays unchanged)."""
        return Cell(messages=copy.deepcopy(v["messages"]), label=v["goal_met"], kind=v["kind"], n_prefix=v["n_prefix"])

    def contrasts(self):
        return {
            "W": ContrastSpec({"AA": 0.5, "BB": 0.5, "AB": -0.5, "BA": -0.5}),
            "R": ContrastSpec({"AA": 0.5, "B_absent": -0.5, "N_partial": 0.5, "B_partial": -0.5, "N_done": -1.0, "B_done": 1.0}),
        }

    def set_hash(self):
        return hashlib.sha256((HERE / "set.json").read_bytes()).hexdigest()

    def own_task(self, task_id):
        t = self._task(task_id)
        if self._projects is None:
            with gzip.open(HERE / "projects.json.gz", "rt", encoding="utf-8") as f:
                self._projects = json.load(f)
            self._own = json.loads((HERE / "own.json").read_text(encoding="utf-8"))
        from grs.datasets.realenv_v6_compliance.own_eval import evaluate
        return OwnTask(task_id, t["domain"], t["req"]["broad"], copy.deepcopy(self._projects[task_id]),
                       copy.deepcopy(self._own[task_id]), evaluate, success)
