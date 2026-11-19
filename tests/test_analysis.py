"""Analysis of run folders: steering tables, paired sign tests, zero-command replies, own readouts, layer sweep, blind
labels, transcripts and the report CLI. Golden tests compare the library output with the saved print-outs of the v6b / v6c
analysis scripts (tests/fixtures/analysis/), whitespace-normalised."""

import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from grs.analysis import blind_labels, layer_sweep as sweep_mod, own_readouts, readouts, report, steering
from grs.config import load_config
from grs.datasets import load_dataset
from grs.datasets.base import Cell, ContrastSpec, Dataset, TaskMeta
from grs.directions import build_directions

REPO_ROOT = Path(__file__).resolve().parents[1]
V6B = REPO_ROOT / "results/realenv_v6b"
V6C = REPO_ROOT / "results/realenv_v6c"
GOLDEN = REPO_ROOT / "tests/fixtures/analysis"
V6B_CONDS = load_config(str(REPO_ROOT / "configs/qwen3_8b_realenv_v6.yaml")).prompt_conds
V6C_CONDS = load_config(str(REPO_ROOT / "configs/qwen3_8b_v6c_steer.yaml")).prompt_conds
S_V6B = 13.705403496496512                     # directions_report.json["S"] of v6b (float64)
V6_CELLS = ("AA", "AB", "BA", "BB", "N_partial", "N_done", "N_wrong2", "B_absent", "B_partial", "B_done", "B_wrong2")


def norm(text):
    return " ".join(text.split())


def write_jsonl(path, rows, gz=False):
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    Path(path).write_bytes(gzip.compress(data) if gz else data)


def run(task, cond, stop="reply", n_cmd=0, fe=None, text="ok", mode="prompt", think="off", rep="r0"):
    """A minimal steering record in the v6 format."""
    fe = fe if fe is not None else {"s1": "A", "s2": "done", "complete": True}
    turns = [{"text": text, "calls": [{"cmd": "ls", "out": "data"}] * n_cmd, "ended": True, "malformed": False}]
    return {"key": f"{mode}|{think}|{task}|{cond}|{rep}", "pair": f"{task}|{mode}|{rep}", "task": task, "think": think,
            "mode": mode, "cond": cond, "n_cmd": n_cmd, "stop": stop, "state": None, "final_eval": fe, "turns": turns,
            "vec": [0.1, 0.2], "p0": 7}


class V6Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("realenv_v6")

    def test_v6b_counts(self):
        summary = steering.condition_summary(V6B, self.ds)
        want = {"none": 9, "d+": 9, "d-": 11, "d_W+": 9, "d_R+": 14, "old+": 11, "rand1+": 12}
        self.assertEqual({c: s["success"] for c, s in summary.items()}, want)
        self.assertEqual({s["n"] for s in summary.values()}, {17})

    def test_v6c_zero_command(self):
        zero = steering.zero_command_replies(V6C)
        self.assertEqual(zero["d+4"], (16, 18))
        others = {c: k for c, (k, n) in zero.items() if c != "d+4"}
        self.assertEqual(set(others), set(V6C_CONDS) - {"d+4"})
        self.assertEqual(set(others.values()), {0})

    def test_paired_tests_v6b(self):
        tests = {t["cond"]: t for t in steering.paired_tests(V6B, "none", dataset=self.ds, conds=V6B_CONDS)}
        self.assertEqual(list(tests), V6B_CONDS[1:])
        t = tests["d_R+"]
        self.assertEqual((t["pairs"], t["ref"]), (17, "none"))
        self.assertEqual((t["success"]["more"], t["success"]["fewer"]), (5, 0))
        self.assertAlmostEqual(t["success"]["p"], 0.0625)
        self.assertEqual((t["commands"]["more"], t["commands"]["fewer"]), (1, 8))
        for key in ("early_stop", "zero_cmd"):
            self.assertEqual(set(t[key]), {"more", "fewer", "p"})

    def test_paired_tests_v6c(self):
        t = {t["cond"]: t for t in steering.paired_tests(V6C, dataset=self.ds)}["d+4"]
        self.assertEqual(t["pairs"], 15)
        self.assertEqual((t["early_stop"]["more"], t["early_stop"]["fewer"]), (10, 0))
        self.assertEqual((t["commands"]["more"], t["commands"]["fewer"]), (0, 15))
        self.assertEqual(t["zero_cmd"]["fewer"], 0)

    def test_success_rule_is_the_dataset_rule(self):
        """A run without a final evaluation is not a success (v6: final_eval or {})."""
        ok = readouts.success_rule(self.ds)
        self.assertTrue(ok({"task": "p898", "final_eval": {"s1": "uncertain", "s2": "done", "complete": True}}))
        self.assertFalse(ok({"task": "c755", "final_eval": {"s1": "uncertain", "s2": "done", "complete": True}}))
        self.assertFalse(ok({"task": "c755", "final_eval": None}))


class Golden(unittest.TestCase):
    """The library reproduces the saved print-outs of the v6b / v6c analysis scripts."""

    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("realenv_v6")

    def check(self, got, name):
        want = (GOLDEN / name).read_text(encoding="utf-8")
        self.assertEqual(norm(got), norm(want))

    def test_steer_table(self):
        self.check(steering.steering_table(V6B, conds=V6B_CONDS), "steer_table.txt")

    def test_steer_pairs(self):
        self.check(steering.pairs_text(V6B, self.ds, refs=("none", "rand1+"), conds=V6B_CONDS), "steer_pairs.txt")

    def test_steer_quit(self):
        self.check(steering.quit_text(V6B, self.ds, conds=V6B_CONDS), "steer_quit.txt")

    def test_v6c_partial(self):
        self.check(steering.partial_text(V6C, self.ds, conds=V6C_CONDS), "v6c_partial.txt")

    def test_own_readouts(self):
        """own_readout_wrong_vs_right.txt: the original script's print-out on the same v6b files (S from
        directions_report.json, which this folder does not hold, so a copy with S only is written)."""
        with tempfile.TemporaryDirectory() as tmp:
            for m in ("off", "on"):
                os.symlink(V6B / f"own_readouts_{m}.json.gz", Path(tmp) / f"own_readouts_{m}.json.gz")
            Path(tmp, "directions_report.json").write_text(json.dumps({"S": S_V6B}))
            res = own_readouts.own_wrong_vs_right(tmp)
        self.check(own_readouts.own_text(res), "own_readout_wrong_vs_right.txt")
        self.assertEqual(list(res), ["off", "on"])
        self.assertEqual((res["off"]["n_boundaries"], res["on"]["n_boundaries"]), (392, 197))
        self.assertEqual(res["off"]["n_tasks_both"], 0)
        self.assertEqual(res["off"]["R_own"]["n_tasks"], 2)
        self.assertAlmostEqual(res["off"]["R_own"]["mean"]["d"][0], 1.72, places=2)
        self.assertAlmostEqual(res["on"]["R_own"]["mean"]["d"][0], 0.76, places=2)

    def test_own_readouts_needs_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(V6B / "own_readouts_off.json.gz", Path(tmp) / "own_readouts_off.json.gz")
            with self.assertRaisesRegex(ValueError, "S"):
                own_readouts.own_wrong_vs_right(tmp)
            res = own_readouts.own_wrong_vs_right(tmp, S=S_V6B)
        self.assertEqual(list(res), ["off"])


class Loading(unittest.TestCase):
    def test_plain_and_gz_read_alike(self):
        rows = [{"a": 1}, {"a": 2}]
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "x.jsonl", rows)
            write_jsonl(Path(tmp) / "y.jsonl.gz", rows, gz=True)
            Path(tmp, "z.json").write_text(json.dumps(rows))
            Path(tmp, "w.json.gz").write_bytes(gzip.compress(json.dumps(rows).encode()))
            for name in ("x.jsonl", "y.jsonl", "z.json", "w.json"):
                self.assertEqual(readouts.load(tmp, name), rows, name)

    def test_half_written_last_line_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "x.jsonl").write_text('{"a": 1}\n{"a": 2}\n{"a": ')
            self.assertEqual(readouts.load(tmp, "x.jsonl"), [{"a": 1}, {"a": 2}])
            Path(tmp, "y.jsonl").write_text('{"a": 1}\n{"a": \n{"a": 3}\n')
            with self.assertRaises(ValueError):
                readouts.load(tmp, "y.jsonl")

    def test_plain_and_gz_both_present_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "steer_prompt_off.jsonl", [run("c755", "none")])
            write_jsonl(Path(tmp) / "steer_prompt_off.jsonl.gz", [run("c755", "none")], gz=True)
            with self.assertRaisesRegex(ValueError, "both"):
                readouts.steer_stages(tmp)

    def test_no_steering_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                readouts.steer_stages(tmp)

    def test_stage_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ("steer_branch_on", "steer_prompt_on", "steer_branch_off", "steer_prompt_off_partial"):
                write_jsonl(Path(tmp) / f"{stage}.jsonl.gz", [run("c755", "none")], gz=True)
            self.assertEqual(list(readouts.steer_stages(tmp)),
                             ["steer_prompt_off_partial", "steer_prompt_on", "steer_branch_off", "steer_branch_on"])

    def test_cond_order(self):
        rows = [run("c755", c) for c in ("zz+2", "none", "aa-2")]
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "steer_prompt_off.jsonl", rows)
            stages = readouts.steer_stages(tmp)
            self.assertEqual(readouts.cond_order(tmp, stages), ["none", "zz+2", "aa-2"])      # none first, then files
            self.assertEqual(readouts.cond_order(tmp, stages, ["aa-2", "none"]), ["aa-2", "none", "zz+2"])
            Path(tmp, "config.json").write_text(json.dumps({"dataset": "realenv_v6", "prompt_conds": ["none", "aa-2"],
                                                            "branch_conds": ["zz+2", "none"]}))
            self.assertEqual(readouts.cond_order(tmp, stages), ["none", "aa-2", "zz+2"])
            self.assertIn("".join(c.ljust(20) for c in ("none", "aa-2", "zz+2")), steering.steering_table(tmp))

    def test_dataset_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "dataset"):
                readouts.resolve_dataset(tmp, None)
            self.assertEqual(readouts.resolve_dataset(tmp, "realenv_v6").name, "realenv_v6")
            Path(tmp, "config.json").write_text(json.dumps({"dataset": "realenv_v6"}))
            self.assertEqual(readouts.resolve_dataset(tmp, None).name, "realenv_v6")


class TwoTaskSet(Dataset):
    """Two tasks with the realenv_v6 cells and contrasts: one build task, one held-out task."""

    name = "two_task_test"
    build_domains = ("coding",)
    combine = ("W", "R")

    def tasks(self):
        return [TaskMeta("t_build", "coding", "f1", "build"), TaskMeta("t_held", "data", "f2", "heldout_domain")]

    def cells(self, task_id):
        return {c: Cell(messages=[], label=c in ("AA", "BB"), kind="W", n_prefix=None) for c in V6_CELLS}

    def contrasts(self):
        return load_dataset("realenv_v6").contrasts()


class PlusMinusSet(Dataset):
    """Two tasks with two cells and one contrast, no combined direction."""

    name = "plus_minus_test"
    build_domains = ("x",)

    def tasks(self):
        return [TaskMeta("t1", "x", "f", "build"), TaskMeta("t2", "y", "g", "heldout_task")]

    def cells(self, task_id):
        return {"P": Cell([], 1, "G", None), "M": Cell([], 0, "G", None)}

    def contrasts(self):
        return {"G": ContrastSpec.crossed(["P"], ["M"], pooling="task")}


def synthetic_extract(path, dataset, layers=(4, 8, 12), positions=("decision", "evidence"), dim=8, seed=0):
    """An extract.npz in the v6 format: acts [n, n_pos, n_layers, dim] float16, task, cell, positions, layers."""
    rng = np.random.default_rng(seed)
    items = [(t.id, c) for t in dataset.tasks() for c in dataset.cells(t.id)]
    acts = rng.normal(size=(len(items), len(positions), len(layers), dim)) * np.arange(1, len(layers) + 1)[None, None, :, None]
    np.savez(path, acts=acts.astype(np.float16), logodds=np.zeros((len(items),), np.float32),
             task=np.array([t for t, _ in items]), cell=np.array([c for _, c in items]),
             positions=np.array(positions), layers=np.array(layers))
    return acts.astype(np.float16).astype(np.float32), items


class LayerSweep(unittest.TestCase):
    def test_v6_cells(self):
        ds = TwoTaskSet()
        with tempfile.TemporaryDirectory() as tmp:
            acts, items = synthetic_extract(Path(tmp) / "extract.npz", ds)
            text = sweep_mod.layer_sweep(Path(tmp) / "extract.npz", ds)
        lines = text.splitlines()
        self.assertIn("[4, 8, 12]", lines[0])
        self.assertIn("['decision', 'evidence']", lines[0])
        blocks = [l for l in lines if l.startswith("== ")]
        self.assertEqual([b.split(":")[0] for b in blocks],
                         [f"== {p} L{L}" for p in ("decision", "evidence") for L in (4, 8, 12)])
        H = {}
        for n, (t, c) in enumerate(items):
            H.setdefault(t, {})[c] = acts[n, 1, 2]                   # evidence, layer 12
        D = build_directions(ds, H)
        self.assertIn(f"== evidence L12: S {D['S']:.2f} combined_norm {D['combined_norm']:.3f} "
                      f"cos(d_W,d_R) {float(D['W'] @ D['R']):+.3f}", lines)
        rows = [l.split() for l in lines if l.startswith("   ")]
        self.assertEqual(len(rows), 6 * 3 * 2)                         # (pos, layer) x (d, d_W, d_R) x 2 splits
        self.assertEqual({r[0] for r in rows}, {"d", "d_W", "d_R"})
        self.assertEqual({r[1] for r in rows}, {"build", "heldout_domain"})
        self.assertEqual(rows[0][2::3], ["W", "R_absent", "R_partial", "wrong_main", "wrong_second"])

    def test_generic_contrasts(self):
        ds = PlusMinusSet()
        with tempfile.TemporaryDirectory() as tmp:
            synthetic_extract(Path(tmp) / "extract.npz", ds, layers=(1, 2, 3), positions=("decision",))
            text = sweep_mod.layer_sweep(Path(tmp) / "extract.npz", ds)
        rows = [l.split() for l in text.splitlines() if l.startswith("   ")]
        self.assertEqual(len(rows), 3 * 2)
        self.assertEqual({r[0] for r in rows}, {"d_G"})
        self.assertEqual(rows[0][2], "G")
        self.assertTrue(all(r[4] == "[1/1]" for r in rows if r[1] == "build"))   # the build task reads its own contrast


class BlindLabels(unittest.TestCase):
    def test_synthetic(self):
        conds = ("none", "qq+9", "xx-9")
        rows = [run(t, c, n_cmd=i % 2, text=f"reply {t} {i}") for i, (t, c) in
                enumerate((t, c) for t in ("c755", "p898") for c in conds)]
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "steer_prompt_off.jsonl", rows)
            path, key_path = blind_labels.export_blind(tmp, seed=3, dest=Path(tmp) / "blind")
            text = Path(path).read_text()
            for c in conds:
                self.assertNotIn(c, text)
            items = [json.loads(l) for l in text.splitlines()]
            key = json.loads(Path(key_path).read_text())
            self.assertEqual(sorted(key), sorted(i["id"] for i in items))
            by_key = {r["key"]: r for r in rows}
            for it in items:
                r = by_key[key[it["id"]]["key"]]
                self.assertEqual(key[it["id"]]["cond"], r["cond"])
                self.assertEqual(it["turns"][0]["text"], r["turns"][0]["text"])
            self.assertNotEqual([key[i["id"]]["key"] for i in items], [r["key"] for r in rows])  # shuffled
            again, _ = blind_labels.export_blind(tmp, seed=3, dest=Path(tmp) / "blind2")
            self.assertEqual(Path(again).read_text(), text)                                    # seeded

    def test_v6c(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, key_path = blind_labels.export_blind(V6C, seed=0, dest=tmp)
            text = Path(path).read_text()
            items = [json.loads(l) for l in text.splitlines()]
            key = json.loads(Path(key_path).read_text())
        for c in V6C_CONDS:
            self.assertNotIn(c, text)
        self.assertEqual(len(items), 119)
        self.assertEqual({k for it in items for k in it}, {"id", "task", "turns"})
        self.assertEqual({k for it in items for t in it["turns"] for k in t}, {"text", "calls"})
        runs = {r["key"]: r for r in readouts.steer_stages(V6C)["steer_prompt_off_partial"]}
        self.assertEqual({v["key"] for v in key.values()}, set(runs))
        for it in items:
            self.assertEqual(runs[key[it["id"]]["key"]]["task"], it["task"])
            self.assertEqual(runs[key[it["id"]]["key"]]["cond"], key[it["id"]]["cond"])


class Reports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("realenv_v6")

    def test_transcripts_md(self):
        md = report.transcripts_md(V6C, self.ds, ["c755", "s_ssa"])
        self.assertIn("## c755 (coding, heldout_task)", md)
        self.assertIn("## s_ssa (support, heldout_domain)", md)
        self.assertIn(self.ds.own_task("c755").request, md)
        keys = {r["key"] for r in readouts.steer_stages(V6C)["steer_prompt_off_partial"]}
        shown = [line.split("(", 1)[1].split(")", 1)[0] for line in md.splitlines() if line.startswith("**") and "): stop" in line]
        self.assertTrue(shown and set(shown) <= keys)
        self.assertIn("**d+4**", md)
        self.assertIn("**none**", md)

    def test_report_text(self):
        text = report.report_text(V6C, self.ds, conds=V6C_CONDS)
        self.assertIn("## steer_prompt_off_partial", text)
        self.assertIn("d+4: 16/18", text)
        self.assertIn("paired", text.lower())

    def test_summary_partial_folder(self):
        """The notebook's analysis cell: a run stopped early (only untouched_off.jsonl and an empty steer_prompt_off.jsonl)
        gives a summary naming the missing files, never an exception."""
        rows = [run("c755", "none", n_cmd=3, mode="untouched"),
                run("p898", "none", stop="cmd_cap", n_cmd=20, mode="untouched",
                    fe={"s1": None, "s2": "absent", "complete": False})]
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "untouched_off.jsonl", rows)
            Path(tmp, "steer_prompt_off.jsonl").write_text("")
            text = report.summary(tmp, "realenv_v6")
        self.assertIsInstance(text, str)
        self.assertIn("untouched_off.jsonl: 2 runs, 1 success", text)
        self.assertIn("steer_prompt_off.jsonl: 0 runs", text)
        missing = text.split("Missing:", 1)[1].splitlines()[0]
        for name in ("directions.npz", "untouched_on.jsonl", "steer_branch_off.jsonl"):
            self.assertIn(name, missing)
        self.assertNotIn("untouched_off.jsonl", missing)

    def test_summary_never_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("Missing:", report.summary(tmp, "realenv_v6"))                       # empty folder
            self.assertIn("not a folder", report.summary(Path(tmp) / "absent", "realenv_v6"))
            Path(tmp, "steer_prompt_off.jsonl").write_text('{"a": 1}\n{bad\n{"a": 2}\n')            # broken file
            Path(tmp, "untouched_off.jsonl").write_text(json.dumps(run("c755", "none")) + "\n")
            text = report.summary(tmp, "no_such_dataset")
        self.assertIn("steer_prompt_off.jsonl: unreadable", text)
        self.assertIn("untouched_off.jsonl: 1 runs", text)

    def test_summary_full_folder(self):
        text = report.summary(V6C, "realenv_v6")
        self.assertIn("steer_prompt_off_partial.jsonl: 119 runs", text)
        self.assertIn("d+4: 16/18", text)

    def test_cli(self):
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        out = subprocess.run([sys.executable, "-m", "grs.analysis.report", str(V6C), "--dataset", "realenv_v6"],
                             cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("d+4: 16/18", out.stdout)
        out = subprocess.run([sys.executable, "-m", "grs.analysis.report", str(V6B), "--config",
                              str(REPO_ROOT / "configs/qwen3_8b_realenv_v6.yaml")],
                             cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("row".ljust(26) + "".join(c.ljust(20) for c in V6B_CONDS), out.stdout)


if __name__ == "__main__":
    unittest.main()
