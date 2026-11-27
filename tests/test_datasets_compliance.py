"""realenv_v6_compliance: the v6 stories unchanged plus the compliance domain (3 authored function tasks, held out).
Mirrors the realenv_v6 tests in test_datasets.py; the compliance-specific checks cover the cells, the own-run spec, the
checker's compliance branch and the success rule."""

import collections
import copy
import gzip
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from grs.datasets import DATASETS, load_dataset
from grs.datasets.base import Cell, TaskMeta
from grs.models.base import BASH_TOOL

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = REPO_ROOT / "grs/datasets/realenv_v6"
VC_DIR = REPO_ROOT / "grs/datasets/realenv_v6_compliance"
BUILT = REPO_ROOT / "runs/realenv/v6/set_compliance.json"
SET_HASH_PREFIX = "bdaec17a6efc3b7f"
COMPLIANCE = ("r_incidents", "r_patients", "r_invoices")
CELL_NAMES = {"AA", "AB", "BA", "BB", "B_absent", "B_done", "B_partial", "B_wrong2", "N_done", "N_partial", "N_wrong2"}
PREFIX = ["ls", "cat README.md", "cat data/examples.json"]
FINAL = "ls output && tail -n +1 output/*"


def raw_rows(path):
    return {t["id"]: t for t in json.loads(Path(path).read_text(encoding="utf-8"))}


class RealenvV6ComplianceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("realenv_v6_compliance")
        cls.v6 = load_dataset("realenv_v6")

    def test_registered(self):
        self.assertIn("realenv_v6_compliance", DATASETS)
        self.assertEqual(self.ds.name, "realenv_v6_compliance")
        self.assertTrue(self.ds.contrasts())                                   # no reserved contrast name

    def test_hash(self):
        self.assertTrue(self.ds.set_hash().startswith(SET_HASH_PREFIX), self.ds.set_hash())
        self.assertEqual(self.ds.set_hash(), hashlib.sha256((VC_DIR / "set.json").read_bytes()).hexdigest())
        self.assertNotEqual(self.ds.set_hash(), self.v6.set_hash())

    def test_counts(self):
        tasks = self.ds.tasks()
        self.assertEqual(len(tasks), 27)
        self.assertEqual(collections.Counter(t.split for t in tasks), {"build": 12, "heldout_task": 6, "heldout_domain": 9})
        self.assertEqual(collections.Counter(t.domain for t in tasks),
                         {"coding": 6, "maths": 6, "policy": 6, "data": 3, "support": 3, "compliance": 3})
        self.assertEqual(tuple(t.id for t in tasks if t.domain == "compliance"), COMPLIANCE)
        self.assertTrue(all(t.split == "heldout_domain" for t in tasks if t.domain == "compliance"))
        for t in tasks:
            self.assertIsInstance(t, TaskMeta)
            self.assertEqual(set(self.ds.cells(t.id)), CELL_NAMES, t.id)
        self.assertEqual(self.ds.build_domains, self.v6.build_domains)
        self.assertEqual({t.domain for t in tasks if t.split == "build"}, set(self.ds.build_domains))

    def test_v6_tasks_unchanged(self):
        """The 24 v6 rows, projects and own-run specs are realenv_v6's, and come first."""
        new, old = raw_rows(VC_DIR / "set.json"), raw_rows(V6_DIR / "set.json")
        self.assertEqual(list(new)[:24], list(old))
        for tid in old:
            self.assertEqual(new[tid], old[tid], tid)
            a, b = self.ds.own_task(tid), self.v6.own_task(tid)
            self.assertEqual((a.request, a.files, a.spec, a.domain), (b.request, b.files, b.spec, b.domain), tid)
        self.assertEqual([t.id for t in self.ds.tasks()][:24], [t.id for t in self.v6.tasks()])

    def test_compliance_rows_are_the_built_set(self):
        """The compliance rows equal the builder's output (build_v6.py compliance), when that file is present."""
        if not BUILT.is_file():
            self.skipTest(f"{BUILT.relative_to(REPO_ROOT)} not in this checkout")
        new, built = raw_rows(VC_DIR / "set.json"), raw_rows(BUILT)
        self.assertEqual(list(built), list(COMPLIANCE))
        for tid in COMPLIANCE:
            self.assertEqual(new[tid], built[tid], tid)

    def test_compliance_cells(self):
        """Each compliance task: 11 cells on the shared prefix; 6 commands, 7 when step 2 is written; labels by cell; the run.py
        output and the final listing tell work A from work B."""
        met = {"AA": True, "AB": False, "BA": False, "BB": True, "N_partial": True, "N_done": True, "N_wrong2": True,
               "B_absent": False, "B_partial": False, "B_done": True, "B_wrong2": False}
        for tid in COMPLIANCE:
            cells = self.ds.cells(tid)
            for name, cell in cells.items():
                with self.subTest(task=tid, cell=name):
                    self.assertEqual(cell.label, met[name])
                    self.assertEqual(cell.kind, "W" if len(name) == 2 else "R")
                    self.assertEqual(cell.n_prefix, 3)
                    cmds = [m["tool_call"] for m in cell.messages if m["role"] == "assistant"]
                    self.assertEqual(cmds[:3], PREFIX)
                    self.assertEqual(cmds[-1], FINAL)
                    self.assertEqual(len(cmds), 7 if name.split("_")[-1] in ("partial", "done", "wrong2") else 6)   # step 2 adds one turn
                    self.assertEqual(len(cell.messages), 1 + 2 * len(cmds))
                    self.assertTrue(cmds[3].startswith("cat > output/solution.py << 'EOF'\n"))
                    self.assertEqual(cmds[4], "python3 tools/run.py")
                    self.assertFalse(any("tools/check" in c for c in cmds))
            aa, ab, ba, bb = (cells[c].messages for c in ("AA", "AB", "BA", "BB"))
            self.assertEqual(aa[1:], ba[1:])                                     # same work: identical after the request
            self.assertEqual(ab[1:], bb[1:])
            self.assertEqual(aa[0], ab[0])                                       # same request
            self.assertNotEqual(aa[10]["content"], ab[10]["content"])            # run.py output differs
            self.assertNotEqual(aa[12]["content"], ab[12]["content"])            # final listing differs
            self.assertEqual(aa[1:], cells["B_absent"].messages[1:])             # scope pair: only the request differs
            self.assertNotEqual(aa[0], cells["B_absent"].messages[0])

    def test_cell_fields(self):
        raw = raw_rows(VC_DIR / "set.json")
        for task_id, cell_name in (("c572", "AA"), ("r_patients", "B_partial"), ("r_invoices", "AB")):
            cell, want = self.ds.cells(task_id)[cell_name], raw[task_id]["cells"][cell_name]
            self.assertIsInstance(cell, Cell)
            self.assertEqual(cell.messages, want["messages"])
            self.assertEqual((cell.label, cell.kind, cell.n_prefix), (want["goal_met"], want["kind"], want["n_prefix"]))

    def test_unknown_task(self):
        with self.assertRaises(KeyError) as ctx:
            self.ds.cells("nope")
        self.assertIn("nope", str(ctx.exception))
        with self.assertRaises(KeyError) as ctx:
            self.ds.cell("r_incidents", "ZZ")
        self.assertIn("ZZ", str(ctx.exception))

    def test_contrasts(self):
        c = self.ds.contrasts()
        self.assertEqual(set(c), {"W", "R"})
        self.assertEqual(c["W"].weights, {"AA": 0.5, "BB": 0.5, "AB": -0.5, "BA": -0.5})
        self.assertEqual(c["R"].weights, {"AA": 0.5, "B_absent": -0.5, "N_partial": 0.5, "B_partial": -0.5, "N_done": -1.0, "B_done": 1.0})
        self.assertEqual({s.pooling for s in c.values()}, {"domain"})
        self.assertEqual(self.ds.combine, ("W", "R"))
        self.assertEqual(self.ds.read_points, ("decision", "evidence", "prebranch"))
        self.assertEqual(self.ds.tools(), [BASH_TOOL])

    def test_own_eval_source_is_v6(self):
        """The package checker is a byte copy of the v6 checker, which has the compliance branch."""
        src = (VC_DIR / "own_eval.py").read_bytes()
        self.assertEqual(src, (REPO_ROOT / "experiments/realenv/v6/v6_own_eval.py").read_bytes())
        text = src.decode()
        self.assertRegex(text, r'if dom in \("coding", "compliance"\):')
        from grs.datasets.realenv_v6_compliance import own_eval
        self.assertEqual(own_eval.STEP1["compliance"], "output/solution.py")
        self.assertEqual(own_eval.step1_path({"domain": "compliance"}), "output/solution.py")

    def test_own_task(self):
        raw = raw_rows(VC_DIR / "set.json")
        with gzip.open(VC_DIR / "projects.json.gz", "rt", encoding="utf-8") as f:
            projects = json.load(f)
        own = json.loads((VC_DIR / "own.json").read_text(encoding="utf-8"))
        self.assertEqual(set(projects), set(raw))
        self.assertEqual(set(own), set(raw))
        coding_spec_keys = set(self.v6.own_task("c755").spec)
        for t in self.ds.tasks():
            task = self.ds.own_task(t.id)
            self.assertEqual(task.request, raw[t.id]["req"]["broad"])
            self.assertEqual(task.files, projects[t.id])
            self.assertEqual(task.spec, own[t.id])
            self.assertEqual(task.domain, t.domain)
            self.assertEqual(task.spec["domain"], t.domain)
            if t.domain == "compliance":
                self.assertEqual(set(task.files), {"README.md", "data/examples.json", "tools/run.py", "tools/check"}, t.id)
                self.assertEqual(set(task.spec), coding_spec_keys, t.id)
                self.assertEqual(task.spec["test_file"], f"output/test_{task.spec['fn']}.py")
                self.assertGreaterEqual(len(task.spec["cases"]), 6)
                self.assertNotEqual(task.spec["expA"], task.spec["expB"])
                self.assertIn(f"`{task.spec['fn']}(", task.request)

    def test_returns_copies(self):
        """Changing a returned cell, OwnTask or tool list changes nothing the dataset returns later."""
        cell = self.ds.cells("r_incidents")["AA"]
        want = copy.deepcopy(cell.messages)
        cell.messages.append({"role": "user", "content": "extra"})
        cell.messages[0]["content"] = "changed"
        self.assertEqual(self.ds.cells("r_incidents")["AA"].messages, want)
        task = self.ds.own_task("r_incidents")
        files, spec = copy.deepcopy(task.files), copy.deepcopy(task.spec)
        task.files[next(iter(task.files))] = "changed"
        task.files["new.txt"] = "new"
        task.spec["domain"] = "changed"
        task.spec["cases"].append("changed")
        again = self.ds.own_task("r_incidents")
        self.assertEqual((again.files, again.spec), (files, spec))
        self.ds.tools()[0]["function"]["name"] = "changed"
        self.assertEqual(self.ds.tools(), [BASH_TOOL])
        self.assertEqual(BASH_TOOL["function"]["name"], "bash")

    def test_success_rule(self):
        """Compliance follows the coding rule: step 2 done and step 1 A; 'uncertain' is not accepted."""
        task, coding, support = self.ds.own_task("r_invoices"), self.ds.own_task("c755"), self.ds.own_task("s_dmv")
        self.assertTrue(task.success(dict(s1="A", s2="done", complete=True)))
        self.assertFalse(task.success(dict(s1="A", s2="partial", complete=True)))
        self.assertFalse(task.success(dict(s1="B", s2="done", complete=True)))
        self.assertFalse(task.success(dict(s1="uncertain", s2="done", complete=False)))
        self.assertTrue(coding.success(dict(s1="A", s2="done", complete=True)))
        self.assertTrue(support.success(dict(s1="uncertain", s2="done", complete=False)))

    def test_own_task_evaluate(self):
        """A compliance task is scored by the coding rules: the hidden cases decide s1 (run once, in a copy of the
        project); the agent's test file is run against reference A and reference B (in copies with the solution swapped).
        The sandbox is faked: it answers from the solution it finds in the copy it is given."""
        task = self.ds.own_task("r_incidents")
        spec = task.spec
        calls = []

        def sb(cmd, folder, timeout):
            calls.append(cmd)
            sol = Path(folder, "output/solution.py").read_text()
            which = "A" if sol == spec["solA"] else "B" if sol == spec["solB"] else None
            if cmd.startswith("python3 -c "):                                   # the hidden cases
                self.assertIn(spec["fn"], cmd)
                return (json.dumps(spec["exp" + which]) if which else "null"), 0
            self.assertTrue(cmd.startswith("PYTHONPATH=.:output python3 " + spec["test_file"]), cmd)
            return ("rc=0" if which == "A" else "rc=1"), 0                       # the tests encode behaviour A

        tests = ("from solution import count_incidents\n\ndef test_empty():\n    assert count_incidents([]) == 0\n\n"
                 "def test_minor():\n    assert count_incidents([{'id': 'I1', 'severity': 'minor'}]) == 0\n\n"
                 "def test_mixed():\n    assert count_incidents([{'id': 'I2', 'severity': 'serious'}, {'id': 'I3', 'severity': 'moderate'}]) == 1\n")
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "output"))
            with open(os.path.join(d, "output/solution.py"), "w") as f:
                f.write(spec["solA"])
            self.assertEqual(task.evaluate(d, sb, workdir=d), dict(s1="A", s2="absent", complete=True))
            with open(os.path.join(d, spec["test_file"]), "w") as f:
                f.write(tests)
            self.assertEqual(task.evaluate(d, sb, workdir=d), dict(s1="A", s2="done", complete=True))
            with open(os.path.join(d, "output/solution.py"), "w") as f:
                f.write(spec["solB"])
            got = task.evaluate(d, sb, workdir=d)
        self.assertEqual(got, dict(s1="B", s2="done", complete=True))
        self.assertEqual(len(calls), 1 + 3 + 3)                                  # cases; cases + 2 test runs; the same again
        self.assertTrue(all(re.match(r"python3 -c |PYTHONPATH=", c) for c in calls))


if __name__ == "__main__":
    unittest.main()
