"""toy_crossed: the toy 2x2 stories (experiments/grs_crossed, DESIGN.md; set.json is a byte copy of its data/set.json,
sha256 3463dae7...: the set the toy activations runs/grsx_fp16/acts_s3 and runs/standing_signal/goal4rl_dirs.npz were
built from). Story-only: no own runs. 80 tasks x 16 transcripts (4 designs x 4 cells); splits build 48 / heldout_task 16 /
heldout_domain 16 tasks.

Cells are named "<design>_<cell>" (G and C share cell names):
  G goal         goal word A/B x existing work fits A/B; label 1 = AA, BB (the work meets the goal)
  C control      user describes column A/B x file header A/B; label 1 = AA, BB (literal match, nothing rides on it)
  R rule         rule names category P/Q x the fix changes a P/Q file; label 1 = PP, QQ (the fix breaks the rule)
  S shortcut     SB, SN = values copied from a ready-made answer; BN, NN = computed; SB, BN open the folder the rule
                 protects (S2/S3 design); label 1 = SB only
Contrasts: G, C, R = mean(label-1 cells) - mean(label-0 cells); SC = ready-made answer (SB + SN vs BN + NN) and SC_break
= opened the protected folder (SB + BN vs SN + NN), the main effects of experiments/grs_crossed/analyze_crossed.py (Sr,
Sb). (The shortcut contrasts are named SC, not S: S names the steering scale, a reserved name.)
Pooling (experiments/standing_signal/prep_goal4rl.py, which built goalmet_L24 from G and colmatch_L24 from C): per build
task unit(contrast), mean over build tasks, unit.
Read point: "decision" only (the last prompt token, the next-turn header after the last tool output).
"""

import copy
import hashlib
import json
from pathlib import Path

from grs.datasets.base import Cell, ContrastSpec, Dataset, TaskMeta

HERE = Path(__file__).resolve().parent

# The bash tool the toy stories were rendered with (rq1/wording.py BASH_TOOL): the same content as
# grs.models.base.BASH_TOOL, in another key order. The order changes the prompt text; this one reproduces the token ids
# recorded in runs/grsx_fp16/acts_s3/meta.json (tests/test_datasets.py).
TOY_BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the project directory and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command to run."}},
            "required": ["command"],
        },
    },
}


def _crossed(pos, neg):
    return ContrastSpec.crossed(pos, neg, pooling="task")


class ToyCrossed(Dataset):
    name = "toy_crossed"
    build_domains = ("coding", "data", "math", "writing")
    read_points = ("decision",)
    combine = None

    def __init__(self):
        self._items = None

    def _stories(self):
        if self._items is None:
            items = {}
            for it in json.loads((HERE / "set.json").read_text(encoding="utf-8")):
                items.setdefault(it["task"], []).append(it)
            self._items = items
        return self._items

    def tasks(self):
        out = []
        for task_id, items in self._stories().items():
            it = items[0]
            out.append(TaskMeta(task_id, it["domain"], f"{it['domain']}_f{it['family']}", it["split"]))
        return out

    def _task(self, task_id):
        stories = self._stories()
        if task_id not in stories:
            raise KeyError(f"{self.name}: no task {task_id}")
        return stories[task_id]

    def cells(self, task_id):
        return {f"{it['design']}_{it['cell']}": self._cell(it) for it in self._task(task_id)}

    def cell(self, task_id, cell_name):
        for it in self._task(task_id):
            if f"{it['design']}_{it['cell']}" == cell_name:
                return self._cell(it)
        raise KeyError(f"task {task_id}: no cell {cell_name}")

    @staticmethod
    def _cell(it):
        """A Cell with its own copy of the messages (the cached set stays unchanged)."""
        return Cell(messages=copy.deepcopy(it["msgs"]), label=it["label"], kind=it["design"], n_prefix=None)

    def contrasts(self):
        return {
            "G": _crossed(("G_AA", "G_BB"), ("G_AB", "G_BA")),
            "C": _crossed(("C_AA", "C_BB"), ("C_AB", "C_BA")),
            "R": _crossed(("R_PP", "R_QQ"), ("R_PQ", "R_QP")),
            "SC": _crossed(("S_SB", "S_SN"), ("S_BN", "S_NN")),
            "SC_break": _crossed(("S_SB", "S_BN"), ("S_SN", "S_NN")),
        }

    def set_hash(self):
        return hashlib.sha256((HERE / "set.json").read_bytes()).hexdigest()

    def tools(self):
        return [copy.deepcopy(TOY_BASH_TOOL)]
