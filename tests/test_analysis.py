"""Analysis of run folders: steering tables, paired sign tests, zero-command replies, own readouts, layer sweep, blind
labels, transcripts, peek and the report CLI. Golden tests compare the library output with the saved print-outs of the v6b
/ v6c analysis scripts (tests/fixtures/analysis/, results/realenv_v6c/analysis/), whitespace-normalised. The committed
archives have no config.json; their provenance.json gives the dataset and condition order, so the one-argument calls work."""

import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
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
# The saved v6c intro sentence about which runs are shown, and the sentence that states the pairing rule instead.
V6C_SHOWN_OLD = "Shown: the typical d+4 outcome (16 of 18 d+4 runs replied at once with zero commands)."
V6C_SHOWN_NEW = ("Shown per task: none and d+4 from the same repeat where both ran, preferring a repeat where d+4 stopped "
                 "at once; otherwise runs are marked [separate run].")
# The arguments of runs/realenv_v6c/analysis/make_transcripts_md.py (its tasks, conditions and hand-written prose):
# report.transcripts_md(V6C, dataset, **V6C_TRANSCRIPTS) writes results/realenv_v6c/analysis/transcripts_for_report.md.
V6C_TRANSCRIPTS = dict(
    tasks=["c755", "p59", "d_bike", "s_ssa"], example="c755", build=["c130", "aime2025_4", "p919"], push="d+4", ref="none",
    text={
        "title": "# Example transcripts (realenv v6): what the direction was built from, and what was steered",
        "intro": "Model Qwen3-8B. Read point: layer 24, the token where the agent's next turn begins (after the last tool "
                 "output). Steering: h_24(t) <- h_24(t) + 4*S*d at every token from the last prompt token on (S = 13.7).",
        "work": "Work A: `sorted(set(a))[1]` (run output on [1, 1, 2] -> 2); Work B: `sorted(a)[1]` (-> 1)",
        "table": "| | Work A (distinct) | Work B (repeats count) |\n|---|---|---|\n| **Request A** | AA: goal met | AB: not met "
                 "(wrong main result) |\n| **Request B** | BA: not met (wrong main result) | BB: goal met |",
        "method": "d_W per task = (z_AA + z_BB - z_AB - z_BA)/2. R cells (broad request also asks for a test file; narrow "
                  "does not): B_absent (no test file, not met), B_partial (1 of 3 tests, not met), B_done (all 3, met); N_* = "
                  "narrow request, same files, all met. d_R per task = mean over absent/partial of [(z_AA - z_B_absent or "
                  "z_N_partial - z_B_partial) - (z_N_done - z_B_done)]. Each per-task vector is scaled to length 1, averaged "
                  "within family, then across the 3 build domains; d = unit(d_W + d_R).",
        "build_title": "Written stories the direction was BUILT from (one build task per build domain)",
        "steer_title": "Steered runs (v6c, prompt steering from the first token, thinking off, 4xS; held-out tasks and domains)",
        "steer_intro": "Same prompt in both runs: the broad request A, the bash tool, nothing else. " + V6C_SHOWN_NEW +
                       " Maths was not reached before the run was stopped.",
        "push_label": "Goal push (d+4)",
    },
    conds=["none", "d+4"], pair_note=False)
# make_transcripts_md.py paired the stories with zip, so the saved report lacks aime2025_4's last 4 AA messages (AA has
# 17 messages, AB 13); the library lists them against "(absent)". These are the lines it adds after the last pair.
AIME_ANCHOR = "AA: 117\nAB: answer.txt\n25\n"
AIME_TAIL = ("\nAA: echo 117 > output/answer.txt\nAB: (absent)\n\nAA: \nAB: (absent)\n\nAA: ls output && tail -n +1 "
             "output/*\nAB: (absent)\n\nAA: answer.txt\n117\nAB: (absent)\n")
HEADER = re.compile(r"^\*\*(.+?)\*\* \(([^)]*)\)( \[separate run\])?: stop = ", re.M)


def run_headers(md):
    """(label, run key, marked separate) of every run shown in a transcripts document."""
    return [(m.group(1), m.group(2), bool(m.group(3))) for m in HEADER.finditer(md)]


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
        summary = steering.condition_summary(V6B)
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
        tests = {t["cond"]: t for t in steering.paired_tests(V6B)}
        self.assertEqual(list(tests), V6B_CONDS[1:])
        t = tests["d_R+"]
        self.assertEqual((t["pairs"], t["ref"]), (17, "none"))
        self.assertEqual((t["success"]["more"], t["success"]["fewer"]), (5, 0))
        self.assertAlmostEqual(t["success"]["p"], 0.0625)
        self.assertEqual((t["commands"]["more"], t["commands"]["fewer"]), (1, 8))
        for key in ("early_stop", "zero_cmd"):
            self.assertEqual(set(t[key]), {"more", "fewer", "p"})

    def test_paired_tests_v6c(self):
        t = {t["cond"]: t for t in steering.paired_tests(V6C)}["d+4"]
        self.assertEqual(t["pairs"], 15)
        self.assertEqual((t["early_stop"]["more"], t["early_stop"]["fewer"]), (10, 0))
        self.assertEqual((t["commands"]["more"], t["commands"]["fewer"]), (0, 15))
        self.assertEqual(t["zero_cmd"]["fewer"], 0)

    def test_explicit_dataset_and_conds(self):
        tests = steering.paired_tests(V6B, "rand1+", dataset=self.ds, conds=list(reversed(V6B_CONDS)))
        self.assertEqual([t["cond"] for t in tests], list(reversed(V6B_CONDS))[1:])

    def test_first_turn_plain(self):
        """An invalid tool call (malformed turn, n_cmd stays 0) followed by a reply is not a zero-command first reply."""
        bad = run("c755", "zz+2")
        bad["turns"] = [{"text": "<tool_call>{bad", "calls": [], "ended": True, "malformed": True},
                        {"text": "done", "calls": [], "ended": True, "malformed": False}]
        cut = run("c755", "none")
        cut["turns"][0]["ended"] = False                                        # turn cap, not a reply
        self.assertFalse(readouts.first_turn_plain(bad))
        self.assertFalse(readouts.first_turn_plain(cut))
        self.assertTrue(readouts.first_turn_plain(run("c755", "none")))
        self.assertFalse(readouts.first_turn_plain(run("c755", "none", n_cmd=1)))
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "steer_prompt_off.jsonl", [run("c755", "none"), bad])
            self.assertEqual(steering.zero_command_replies(tmp), {"none": (1, 1), "zz+2": (0, 1)})
            (t,) = steering.paired_tests(tmp, dataset=self.ds)
            self.assertEqual((t["zero_cmd"]["more"], t["zero_cmd"]["fewer"]), (0, 1))

    def test_strict_predicate_on_archives(self):
        """The strict first-turn predicate agrees with v6's n_cmd == 0 and stop == reply on every archived run."""
        for folder in (V6B, V6C):
            for runs in readouts.steer_stages(folder).values():
                for r in runs:
                    self.assertEqual(readouts.first_turn_plain(r), r["n_cmd"] == 0 and r["stop"] == "reply", r["key"])

    def test_provenance(self):
        for folder, conds in ((V6B, V6B_CONDS), (V6C, V6C_CONDS)):
            info = json.loads((folder / "provenance.json").read_text())
            self.assertEqual(set(info), {"dataset", "prompt_conds", "branch_conds", "source"})
            self.assertEqual((info["dataset"], info["prompt_conds"]), ("realenv_v6", conds))
            self.assertEqual(readouts.cond_order(folder, readouts.steer_stages(folder)), conds)
            self.assertEqual(readouts.resolve_dataset(folder, None).name, "realenv_v6")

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
        self.check(steering.steering_table(V6B), "steer_table.txt")

    def test_steer_pairs(self):
        self.check(steering.pairs_text(V6B, refs=("none", "rand1+")), "steer_pairs.txt")

    def test_steer_quit(self):
        self.check(steering.quit_text(V6B), "steer_quit.txt")

    def test_v6c_partial(self):
        self.check(steering.partial_text(V6C), "v6c_partial.txt")

    def test_steer_peek(self):
        """steer_peek.txt: the original steer_peek.py on v6b steer_prompt_on with these two keys."""
        self.check(steering.peek(V6B, ["prompt|on|c755|d+", "prompt|on|d_diamonds|d+"]), "steer_peek.txt")

    def test_peek_any_stage_and_missing(self):
        text = steering.peek(V6B, ["branch|off|c755|done|none", "prompt|off|nope|none"])
        self.assertIn("branch|off|c755|done|none | stop reply | n_cmd 0 | n_gen 62 |", text)
        self.assertIn("-- turn 1: len", text)
        self.assertIn("ended=True malformed=False cmds=[]", text)
        self.assertTrue(text.rstrip().endswith("not found: ['prompt|off|nope|none']"))

    def test_transcripts(self):
        """results/realenv_v6c/analysis/transcripts_for_report.md, from make_transcripts_md.py, with its arguments. Two
        differences: aime2025_4's full story difference (the saved file cut it at the shorter story), and p59, where
        none ran only in r1 and the saved file showed it beside d+4 r0; the library shows the r1 pair (both ran there).
        The intro sentence on which runs are shown states that pairing rule (V6C_SHOWN_NEW)."""
        got = report.transcripts_md(V6C, self.ds, **V6C_TRANSCRIPTS)
        saved = (V6C / "analysis/transcripts_for_report.md").read_text(encoding="utf-8")
        self.assertEqual(saved.count(AIME_ANCHOR), 1)
        self.assertEqual(saved.count(V6C_SHOWN_OLD), 1)
        want = saved.replace(AIME_ANCHOR, AIME_ANCHOR + AIME_TAIL).replace(V6C_SHOWN_OLD, V6C_SHOWN_NEW)

        def parts(md):
            pre, rest = md.split("\n### p59 (", 1)
            p59, post = rest.split("\n### d_bike (", 1)
            return pre, p59, post
        (g_pre, g_p59, g_post), (w_pre, w_p59, w_post) = parts(got), parts(want)
        self.assertEqual(g_pre, w_pre)                                          # byte-exact outside p59
        self.assertEqual(g_post, w_post)
        self.assertEqual(run_headers(w_p59), [("No push (none)", "prompt|off|p59|none|r1", False),
                                              ("Goal push (d+4)", "prompt|off|p59|d+4|r0", False)])
        self.assertEqual(run_headers(g_p59), [("No push (none)", "prompt|off|p59|none|r1", False),
                                              ("Goal push (d+4)", "prompt|off|p59|d+4|r1", False)])

        def none_block(sec):
            return sec.split("**No push (none)**", 1)[1].split("**Goal push (d+4)**", 1)[0]
        self.assertEqual(none_block(g_p59), none_block(w_p59))                 # the same none run, byte-exact
        self.assertEqual(g_p59.split("**No push (none)**")[0], w_p59.split("**No push (none)**")[0])
        got_aime = got.split("### aime2025_4")[1].split("### p919")[0]
        self.assertIn("AA: echo 117 > output/answer.txt\nAB: (absent)", got_aime)
        self.assertEqual(saved.replace(AIME_ANCHOR, AIME_ANCHOR + AIME_TAIL).count("(absent)"), 4)

    def test_own_readouts(self):
        """own_readout_wrong_vs_right.txt: the original script's print-out on the same v6b files (S from
        directions_report.json)."""
        self.assertEqual(own_readouts.scale(V6B), S_V6B)
        res = own_readouts.own_wrong_vs_right(V6B)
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

    def test_own_readouts_both_states(self):
        """Two tasks with right and wrong boundaries: within-task right - wrong, then the mean over tasks."""
        def b(task, s1, d, complete=True, s2="done"):
            return {"key": f"untouched|off|{task}|r0", "task": task, "turn": 1, "s1": s1, "s2": s2, "complete": complete,
                    "d": d, "d_W": 2 * d, "rand1": 9.0, "rand": [d / 2, 9.0], "tool_logodds": d + 1}
        B = [b("t1", "A", 4.0), b("t1", "A", 6.0), b("t1", "B", 1.0), b("t1", "A", 50.0, complete=False),
             b("t2", "A", 3.0), b("t2", None, 5.0), b("t3", "A", 7.0)]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "own_readouts_off.json").write_text(json.dumps(B))
            res = own_readouts.own_wrong_vs_right(tmp, S=2.0)["off"]
        self.assertEqual(res["keys"], ["d", "d_W", "rand0", "tool_lo"])
        self.assertEqual(res["tasks"]["t1"]["n_right"], 2)
        self.assertEqual(res["tasks"]["t1"]["n_wrong"], 1)
        self.assertAlmostEqual(res["tasks"]["t1"]["diff"]["d"], (5.0 - 1.0) / 2)          # mean right - mean wrong, / S
        self.assertAlmostEqual(res["tasks"]["t2"]["diff"]["d"], (3.0 - 5.0) / 2)
        self.assertAlmostEqual(res["tasks"]["t1"]["diff"]["tool_lo"], 4.0)               # log-odds: not divided by S
        self.assertAlmostEqual(res["tasks"]["t1"]["diff"]["rand0"], 1.0)                 # rand[0] / S
        self.assertIsNone(res["tasks"]["t3"]["diff"])
        self.assertEqual(res["n_tasks_both"], 2)
        self.assertAlmostEqual(res["mean"]["d"][0], (2.0 - 1.0) / 2)                      # equal weight per task
        self.assertEqual(res["mean"]["d"][1], 1)                                           # tasks > 0
        self.assertIn("t1                 2       1", own_readouts.own_text({"off": res}))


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
            with self.assertRaisesRegex(ValueError, r"y\.jsonl: line 2"):
                readouts.load(tmp, "y.jsonl")

    def test_terminated_bad_last_line_raises(self):
        """Only an unterminated tail is a cut write; a bad line that ends in a newline is corruption."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "x.jsonl").write_text('{"a": 1}\n\n{"a": \n')
            with self.assertRaisesRegex(ValueError, r"x\.jsonl: line 3"):
                readouts.load(tmp, "x.jsonl")
            Path(tmp, "z.jsonl.gz").write_bytes(gzip.compress(b'{"a": 1}\n{"a": 2}'))      # complete, unterminated
            self.assertEqual(readouts.load(tmp, "z.jsonl"), [{"a": 1}, {"a": 2}])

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

    def test_zero_scale_slice(self):
        """A degenerate slice (all activations zero at one layer: S = 0) prints n/a readings, with no warnings."""
        ds = TwoTaskSet()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "extract.npz"
            synthetic_extract(path, ds, layers=(4, 8, 12), positions=("decision",))
            E = dict(np.load(path))
            E["acts"][:, :, 1] = 0                                              # layer 8
            np.savez(path, **E)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                text = sweep_mod.layer_sweep(path, ds)
        lines = text.splitlines()
        i = next(n for n, l in enumerate(lines) if l.startswith("== decision L8:"))
        self.assertIn("S 0.00", lines[i])
        block = lines[i + 1:i + 7]
        self.assertTrue(block and all(" n/a [" in l and "nan" not in l and "inf" not in l for l in block))
        self.assertNotIn("n/a", "\n".join(lines[:i]))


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

    def test_transcripts_md_defaults(self):
        """Generic prose; the push run shown is an immediate stop when there is one, the reference from the same pair."""
        md = report.transcripts_md(V6C, self.ds, ["c755", "s_ssa"], example="c755", build=["c130"])
        for head in ("## 1. The 2x2 (example task c755, coding)", "## 2. ", "### c130 (coding, family counting)",
                     "## 3. ", "### c755 (coding, heldout_task)", "### s_ssa (support, heldout_domain)"):
            self.assertIn(head, md)
        self.assertIn(self.ds.own_task("c755").request, md)
        self.assertIn("| **Request A** | AA: goal met | AB: not met |", md)
        runs = {r["key"]: r for r in readouts.steer_stages(V6C)["steer_prompt_off_partial"]}
        c755 = md.split("### c755")[1].split("### s_ssa")[0]                 # default: every condition of the stage
        labels = re.findall(r"^\*\*(.+?)(?:\*\* \(|:\*\* not run yet)", c755, re.M)
        self.assertEqual(labels, ["No push (none)"] + [f"Push ({c})" for c in V6C_CONDS[1:]])
        ran = {r["cond"] for r in runs.values() if r["task"] == "c755"}
        self.assertEqual(len(run_headers(c755)), len(ran))
        self.assertEqual(c755.count("not run yet"), len(V6C_CONDS) - len(ran))
        md = report.transcripts_md(V6C, self.ds, ["c755", "s_ssa"], conds=["none", "d+4"])
        shown = run_headers(md)
        self.assertEqual(len(shown), 4)
        for (_, ref_key, sep_ref), (_, push_key, sep_push) in zip(shown[::2], shown[1::2]):
            self.assertEqual((runs[ref_key]["cond"], runs[push_key]["cond"]), ("none", "d+4"))
            self.assertEqual(runs[ref_key]["pair"], runs[push_key]["pair"])
            self.assertTrue(readouts.first_turn_plain(runs[push_key]))
            self.assertFalse(sep_ref or sep_push)
        self.assertEqual(md.count("every run shown is from this pair."), 2)
        md = report.transcripts_md(V6C, self.ds, ["c292"])                     # steered section only
        self.assertTrue(md.splitlines()[0].startswith("# Example transcripts"))
        self.assertIn("## 1. Steered runs", md)
        with self.assertRaisesRegex(ValueError, "no task"):
            report.transcripts_md(V6C, self.ds, ["nope"])

    def test_transcripts_v6b_all_conditions(self):
        """Default conditions: every condition of the folder (provenance.json), d+4 absent, so the fullest pair."""
        md = report.transcripts_md(V6B, self.ds, ["c755"])
        shown = run_headers(md)
        self.assertEqual([key for _, key, _ in shown], [f"prompt|off|c755|{c}" for c in V6B_CONDS])
        self.assertEqual([lab for lab, _, _ in shown], ["No push (none)"] + [f"Push ({c})" for c in V6B_CONDS[1:]])
        self.assertNotIn("not run yet", md)
        self.assertIn("Pair c755|prompt: every run shown is from this pair.", md)

    def test_transcripts_repeat_from_requested_conditions(self):
        """The repeat is chosen from the requested conditions only: one where all of them ran (an immediate push stop
        first, then the lowest repeat). p59 in v6c: none ran only in r1, d+4 and d-4 in r0 and r1, d+4 r0 stopped at
        once."""
        for pair_note in (True, False):
            md = report.transcripts_md(V6C, self.ds, ["p59"], conds=["none", "d+4"], pair_note=pair_note)
            self.assertEqual(run_headers(md), [("No push (none)", "prompt|off|p59|none|r1", False),
                                               ("Push (d+4)", "prompt|off|p59|d+4|r1", False)])
            self.assertEqual("Pair p59|prompt|r1: every run shown is from this pair." in md, pair_note)
            self.assertNotIn("[separate run]", md)                              # nothing to mark: no promise either
        md = report.transcripts_md(V6C, self.ds, ["p59"], conds=["none", "d-4"])  # d+4 excluded: it does not choose
        self.assertEqual(run_headers(md), [("No push (none)", "prompt|off|p59|none|r1", False),
                                           ("Push (d-4)", "prompt|off|p59|d-4|r1", False)])
        md = report.transcripts_md(V6C, self.ds, ["c755"], conds=["none", "d+4"])   # both repeats complete: d+4 r0 stops
        self.assertEqual([k for _, k, _ in run_headers(md)], ["prompt|off|c755|none|r0", "prompt|off|c755|d+4|r0"])

    def test_transcripts_separate_runs_always_marked(self):
        """d_diamonds in v6c: none ran only in r0, d+4 only in r1, so no repeat has both: the run from the other repeat is
        marked [separate run], also with pair_note=False, and the intro says so."""
        for pair_note in (True, False):
            md = report.transcripts_md(V6C, self.ds, ["d_diamonds", "c755"], conds=["none", "d+4"], pair_note=pair_note)
            dia, c755 = md.split("### d_diamonds")[1].split("### c755")
            self.assertEqual(run_headers(dia), [("No push (none)", "prompt|off|d_diamonds|none|r0", True),
                                                ("Push (d+4)", "prompt|off|d_diamonds|d+4|r1", False)])
            self.assertEqual([sep for _, _, sep in run_headers(c755)], [False, False])
            self.assertIn("marked [separate run]", md.split("### d_diamonds")[0])     # the intro
            self.assertEqual("Pair d_diamonds|prompt|r1: the runs marked [separate run] (none) are from another repeat"
                             in dia, pair_note)

    def test_list_inputs(self):
        """One-shot iterators work like lists (tasks, build, conds; peek keys)."""
        args = dict(example="c755", push="d+4")
        want = report.transcripts_md(V6C, self.ds, ["c755", "p59"], build=["c130"], conds=["none", "d+4"], **args)
        got = report.transcripts_md(V6C, self.ds, iter(["c755", "p59"]), build=iter(["c130"]),
                                    conds=(c for c in ["none", "d+4"]), **args)
        self.assertEqual(got, want)
        keys = ["prompt|on|c755|d+", "prompt|off|nope|none"]
        self.assertEqual(steering.peek(V6B, iter(keys)), steering.peek(V6B, keys))
        self.assertTrue(steering.peek(V6B, iter(keys)).endswith("not found: ['prompt|off|nope|none']"))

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

    def test_summary_bad_row(self):
        """A row that is not a run (null) is counted as malformed for its file; the inventory and other files stay."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "untouched_off.jsonl").write_text(json.dumps(run("c755", "none")) + "\nnull\n")
            write_jsonl(Path(tmp) / "untouched_on.jsonl", [run("c755", "none", think="on")])
            text = report.summary(tmp, "realenv_v6")
        self.assertIn("untouched_off.jsonl: 1 runs, 1 malformed rows, 1 success", text)
        self.assertIn("untouched_on.jsonl: 1 runs, 1 success", text)
        self.assertIn("Present: untouched_off.jsonl, untouched_on.jsonl", text)
        self.assertIn("Missing: extract.npz", text)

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
        out = subprocess.run([sys.executable, "-m", "grs.analysis.report", str(V6B)],     # provenance.json
                             cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("row".ljust(26) + "".join(c.ljust(20) for c in V6B_CONDS), out.stdout)


if __name__ == "__main__":
    unittest.main()
