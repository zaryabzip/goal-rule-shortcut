"""Stages and driver (grs/stages.py, grs/run.py) with a fake engine: scripted turns per run key, no model weights.

The fake engine keeps the engine contract (a run goes to step() only with unread tokens: new, or after extend(); never
after release(); at most n_slots runs hold a cache) and counts time on a fake clock (one second per step), so a tiny
run_hours stops a stage after a known number of steps. Commands run in a fake sandbox (touch / ln -s / big output).
"""

import base64
import contextlib
import copy
import gzip
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import grs.engine
import grs.sandbox
import grs.stages
from grs import run as grs_run
from grs.config import RunConfig, config_hash
from grs.datasets import DATASETS, load_dataset
from grs.datasets.base import Cell, ContrastSpec, Dataset, OwnTask, TaskMeta
from grs.directions import build_directions, random_directions, unit
from grs.engine import RunState
from grs.models import get_adapter
from tests.helpers_tokenizer import FakeTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path(os.environ.get("GRS_RESEARCH_REPO", REPO_ROOT.parent / "rule-violation-mechanisms"))
V6B_RUNS = RESEARCH / "runs" / "realenv_v6b"
H = 8
HEADER_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# ------------------------------------------------------------------ fakes
class OffsetTokenizer(FakeTokenizer):
    """FakeTokenizer with tok(text, return_offsets_mapping=True) as fast tokenizers have it."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = self.encode(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            offsets, at = [], 0
            for i in ids:
                n = len(self.decode([i]))
                offsets.append((at, at + n))
                at += n
            out["offset_mapping"] = offsets
        return out


def qwen3_tok():
    meta = json.loads((REPO_ROOT / "tests/fixtures/templates/qwen3.json").read_text())
    return OffsetTokenizer((REPO_ROOT / "tests/fixtures/templates/qwen3.jinja").read_text(), meta["added_tokens"],
                           meta["bos_token"], meta["eos_token"], meta["pad_token"], meta["unk_token"])


def story(task_id, a, b):
    return [{"role": "user", "content": f"Task {task_id}: request {a}."},
            {"role": "assistant", "tool_call": "cat notes.txt"},
            {"role": "tool", "content": f"notes for {task_id}\n"},
            {"role": "assistant", "tool_call": "cat output/result.txt"},
            {"role": "tool", "content": f"result {b} of {task_id}\n"}]


def evaluate_two(task_id, d, spec, sb, workdir):
    """s1 = A when output/a.txt exists; s2 = done / absent from output/b.txt; output/boom raises."""
    if os.path.exists(os.path.join(d, "output", "boom")):
        raise RuntimeError("checker failed")
    s1 = "A" if os.path.exists(os.path.join(d, "output", "a.txt")) else None
    s2 = "done" if os.path.exists(os.path.join(d, "output", "b.txt")) else "absent"
    return dict(s1=s1, s2=s2, complete=s1 is not None)


class TwoTaskDataset(Dataset):
    """Two held-out tasks with own runs (t1, t2) and one build task (b1) so directions can be built."""

    name = "two_task"
    build_domains = ("x",)
    read_points = ("decision", "evidence")
    combine = ("W", "R")
    TASKS = (TaskMeta("b1", "x", "x_f1", "build"), TaskMeta("t1", "x", "x_f2", "heldout_task"),
             TaskMeta("t2", "y", "y_f1", "heldout_domain"))

    def tasks(self):
        return list(self.TASKS)

    def cells(self, task_id):
        return {c: Cell(story(task_id, c[0], c[1]), c[0] == c[1], "W", None) for c in ("AA", "AB", "BA", "BB")}

    def contrasts(self):
        return {"W": ContrastSpec({"AA": 0.5, "BB": 0.5, "AB": -0.5, "BA": -0.5}),
                "R": ContrastSpec({"AA": 1.0, "AB": -1.0})}

    def set_hash(self):
        return "two-task-set-1"

    def own_task(self, task_id):
        domain = next(t.domain for t in self.TASKS if t.id == task_id)
        return OwnTask(task_id, domain, f"Please do task {task_id}.", {"README.md": "hello\n"}, {},
                       evaluate_two, lambda ev, dom: ev["s1"] == "A" and ev["s2"] == "done")


def fake_run_cmd(cmd, run_dir, timeout=60, out_bytes=None):
    words = cmd.split()
    if words[:1] == ["touch"]:
        for w in words[1:]:
            p = os.path.join(run_dir, w)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Path(p).touch()
        return "", 0
    if words[:2] == ["ln", "-s"]:
        os.symlink(words[2], os.path.join(run_dir, words[3]))
        return "", 0
    if words[:1] == ["big"]:
        return "x" * 9000, 0
    return f"ran {cmd}", 0


class SyncExecutor:
    """ThreadPoolExecutor stand-in that runs each job at submit (a deterministic order of events)."""

    def __init__(self, max_workers=None):
        pass

    def submit(self, fn, *args):
        from concurrent.futures import Future
        fut = Future()
        try:
            fut.set_result(fn(*args))
        except BaseException as e:
            fut.set_exception(e)
        return fut

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class OutOfMemoryError(RuntimeError):
    """Named like torch.OutOfMemoryError (the stage code knows it by name)."""


def call(cmd):
    return "<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": cmd}}) + "\n</tool_call><|im_end|>"


def reply(text="Done."):
    return text + "<|im_end|>"


def default_script(run):
    """Own runs: rep 0 writes both deliverables, rep 1 only the first; branch runs reply. Thinking on adds a think block."""
    n = len(run.turns)
    if run.mode == "branch":
        text = reply("ok")
    elif run.key.endswith("|r1"):
        text = [call("touch output/a.txt"), reply("All done.")][min(n, 1)]
    else:
        text = [call("touch output/a.txt"), call("touch output/b.txt"), reply()][min(n, 2)]
    return ("<think>\nthinking\n</think>\n\n" + text) if run.think == "on" else text


class FakeEngine:
    """midturn: with waiting > 0, one turn ends per call (as the fast engine returns at the first ended turn); the other
    runs get MID_CHUNK more tokens and stay mid-turn. oom_keys: OOM whenever that run is stepped; oom_many_keys: OOM
    (before touching any run) while that run is stepped together with others."""

    MID_CHUNK = 5

    def __init__(self, clock, script=default_script, hidden=H, n_layers=36, slots=2, oom_keys=(), midturn=False,
                 oom_many_keys=()):
        self.tok = qwen3_tok()
        self.adapter = get_adapter("Qwen/Qwen3-8B")
        self.adapter.bind(self.tok)
        self.clock, self.script, self.hidden, self.n_layers, self.slots = clock, script, hidden, n_layers, slots
        self.oom_keys, self.oom_many_keys, self.midturn = set(oom_keys), set(oom_many_keys), midturn
        self.n_oom = self.n_mid = self.released_mid_turn = 0
        self.stepped, self.need_extend, self.released, self.held = [], set(), set(), set()
        self.max_held = 0
        self.n_forward_read = 0
        self.loaded = None

    @property
    def n_slots(self):
        return self.slots

    def load(self, cfg):
        self.loaded = cfg
        self.n_read = len(cfg.read_layers)

    def forward_read(self, seqs, positions):
        self.n_forward_read += 1
        acts = np.zeros((len(seqs), len(positions[0]), self.n_read, self.hidden), np.float16)
        lo = np.zeros(len(seqs), np.float32)
        for n, (s, pos) in enumerate(zip(seqs, positions)):
            for j, p in enumerate(pos):
                seed = hash(tuple(s[:p + 1])) % (2 ** 32)
                v = np.random.default_rng(seed).normal(size=self.hidden)
                for li in range(self.n_read):
                    acts[n, j, li] = v + li
            lo[n] = (sum(s) % 1000) / 100.0
        return acts, lo

    def step(self, runs, waiting=0):
        self.clock.t += 1.0
        if len(runs) > 1 and any(r.key in self.oom_many_keys for r in runs):
            self.n_oom += 1
            raise OutOfMemoryError("CUDA out of memory (fake, several runs)")
        ended = []
        for r in runs:
            assert r.key not in self.need_extend, f"{r.key}: stepped again without extend()"
            assert r.key not in self.released, f"{r.key}: stepped after release()"
            assert len(r.ids) + len(r.partial) > 0
            if r.key in self.oom_keys:
                raise OutOfMemoryError("CUDA out of memory (fake)")
            self.held.add(r.key)
            self.max_held = max(self.max_held, len(self.held))
            assert len(self.held) <= self.slots, f"{len(self.held)} runs hold a cache, slots {self.slots}"
            full = self.tok.encode(self.script(r))[:r.turn_cap]
            assert full[:len(r.partial)] == r.partial, f"{r.key}: partial turn is not a prefix of its turn"
            take = len(full)
            if self.midturn and waiting and ended:                     # a turn ended already in this call
                take = min(len(full), len(r.partial) + self.MID_CHUNK)
            r.partial.extend(full[len(r.partial):take])
            self.stepped.append((r.key, len(r.turns)))
            if len(r.partial) == len(full):
                self.need_extend.add(r.key)
                ended.append(r)
            else:
                self.n_mid += 1                                         # left mid-turn, partial kept
        return ended

    def extend(self, run, token_ids):
        run.ids = run.ids + run.partial + [int(t) for t in token_ids]
        run.partial = []
        self.need_extend.discard(run.key)

    def release(self, run):
        self.released_mid_turn += bool(run.partial)
        self.released.add(run.key)
        self.held.discard(run.key)


class FitsEngine(FakeEngine):
    """The engine interface of task 6 fix round 1: admission by fits(runs) (KV need), no slot count."""

    n_slots = None

    def fits(self, runs):
        assert len({r.key for r in runs}) == len(runs)
        return len(runs) <= self.slots


# ------------------------------------------------------------------ helpers
def make_cfg(out_dir, **over):
    base = dict(model="test/model", revision=None, dataset="two_task",
                stages=["untouched_off", "steer_prompt_off", "steer_branch_off", "untouched_on"],
                read_points=["decision", "evidence"], prompt_conds=["none", "d+", "rand1-4"],
                branch_conds=["none", "d+", "rand1-4"], prompt_reps={"off": 1, "on": 1}, branch_reps=1,
                branch_kinds=[], out_dir=str(out_dir) + "/", source_dir=None, run_hours=11.0)
    base.update(over)
    return RunConfig(**base)


def write_directions(out_dir, hidden=H):
    rng = np.random.default_rng(7)
    d = {k: unit(rng.normal(size=hidden)).astype(np.float32) for k in ("d", "d_W", "d_R", "old", "colmatch")}
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "directions.npz"), **d, rand=random_directions(hidden, 20, 2026),
             S=np.float32(3.0), combined_norm=np.float32(1.5))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def ids_of(rec):
    return np.frombuffer(base64.b64decode(rec["ids_b64"]), np.int32).tolist()


class Harness:
    """Patches for one run() call: fake sandbox, the two-task dataset, a fake engine per call, a fake clock."""

    def __init__(self, test, engine_cls=None, **engine_kw):
        self.test, self.engine_kw, self.engines = test, engine_kw, []
        self.engine_cls = engine_cls or FakeEngine
        self.clock = FakeClock()

    def make_engine(self, name):
        e = self.engine_cls(self.clock, **self.engine_kw)
        self.engines.append(e)
        return e

    def run(self, cfg, code_hash="code-1", quiet=True):
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(grs.sandbox, "startup_check", lambda: ("probe ok", "fake")))
            stack.enter_context(mock.patch.object(grs.sandbox, "run_cmd", fake_run_cmd))
            stack.enter_context(mock.patch.object(grs.engine, "get_engine", self.make_engine))
            stack.enter_context(mock.patch.dict(DATASETS, {"two_task": TwoTaskDataset}))
            stack.enter_context(mock.patch.object(grs.stages, "clock", self.clock))
            if quiet:
                stack.enter_context(contextlib.redirect_stdout(out))
            done = grs_run.run(cfg, code_hash=code_hash)
        self.output = out.getvalue()
        return done


def stage_rows(out_dir):
    """{stage file: rows} for every finished-runs file in out_dir."""
    names = ("untouched_off", "steer_prompt_off", "steer_branch_off", "untouched_on", "steer_prompt_on", "steer_branch_on")
    return {n: read_jsonl(os.path.join(out_dir, n + ".jsonl")) for n in names}


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


# ------------------------------------------------------------------ the brief's three tests
class DriverTest(TempDirTest):
    PLANNED = 4 + 2 * 3 + 2 * 2 * 3 + 4      # untouched off, prompt (2 tasks x 3 conds), branch (2 kinds), untouched on

    def test_resume_no_duplicates(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        # Stop after 6 steps of the fake clock: elapsed + 1.5 x last step (1 s) + 300 s margin > limit.
        self.assertFalse(h.run(make_cfg(out, run_hours=(300 + 1.5 + 5.5) / 3600)))
        first = sum(len(v) for v in stage_rows(out).values())
        self.assertGreater(first, 0)
        self.assertLess(first, self.PLANNED)
        self.assertTrue(any(read_json_list(out / f"{n}_active.json") for n in stage_rows(out)))
        self.assertTrue(h.run(make_cfg(out)))                   # run_hours is not hashed: the folder continues
        rows = [r for v in stage_rows(out).values() for r in v]
        keys = [r["key"] for r in rows]
        self.assertEqual(len(keys), len(set(keys)), "a run key was written twice")
        self.assertEqual(len(keys), self.PLANNED)
        for n in ("untouched_off", "steer_prompt_off", "steer_branch_off", "untouched_on"):
            self.assertEqual(read_json_list(out / f"{n}_active.json"), [])
        for f in ("solvability_off.json", "own_readouts_off.json", "states_off.json", "solvability_on.json",
                  "own_readouts_on.json", "config.json", "meta.json", "versions.json"):
            self.assertTrue((out / f).exists(), f)
        self.assertLessEqual(max(e.max_held for e in h.engines), 2)
        # Resumed runs (project folders restored from their last snapshot) end exactly as uninterrupted runs do.
        ref = self.tmp / "ref"
        write_directions(ref)
        self.assertTrue(Harness(self).run(make_cfg(ref)))
        for name, got in stage_rows(out).items():
            want = {r["key"]: r for r in stage_rows(ref)[name]}
            self.assertEqual({r["key"]: r for r in got}, want, name)
        for f in ("states_off.json", "solvability_off.json"):
            self.assertEqual(json.loads((out / f).read_text()), json.loads((ref / f).read_text()), f)
        for f in ("own_readouts_off.json", "own_readouts_on.json"):   # rows follow the finish order (threads), as v6
            rows = [sorted(json.loads((d / f).read_text()), key=lambda m: (m["key"], m["turn"])) for d in (out, ref)]
            self.assertEqual(rows[0], rows[1], f)

    def test_admission_by_fits(self):
        # An engine with fits(runs) (KV need) instead of n_slots: runs in their tools count as admitted.
        out, ref = self.tmp / "out", self.tmp / "ref"
        write_directions(out)
        write_directions(ref)
        h = Harness(self, engine_cls=FitsEngine, slots=3)
        self.assertTrue(h.run(make_cfg(out)))
        self.assertEqual(h.engines[0].max_held, 3)
        self.assertTrue(Harness(self).run(make_cfg(ref)))
        for name, got in stage_rows(out).items():
            self.assertEqual({r["key"]: r for r in got}, {r["key"]: r for r in stage_rows(ref)[name]}, name)

    def assert_same_records(self, out, ref):
        for name, got in stage_rows(out).items():
            self.assertEqual({r["key"]: r for r in got}, {r["key"]: r for r in stage_rows(ref)[name]}, name)

    def test_resume_mid_turn(self):
        # One turn ends per step (the fast engine with waiting > 0): the stop finds runs with a partial turn; it is
        # dropped (not in ids, not in n_gen) and the turn restarts on resume, giving the uninterrupted records.
        out, ref = self.tmp / "out", self.tmp / "ref"
        write_directions(out)
        write_directions(ref)
        h = Harness(self, midturn=True, slots=3)
        stops = 0
        cfg = make_cfg(out, run_hours=(300 + 1.5 + 3.5) / 3600)
        with mock.patch.object(grs.stages, "ThreadPoolExecutor", SyncExecutor):   # deterministic stop points
            while not h.run(cfg):
                stops += 1
                self.assertLess(stops, 60)
        self.assertGreater(stops, 3)
        self.assertGreater(sum(e.n_mid for e in h.engines), 0)
        self.assertGreater(sum(e.released_mid_turn for e in h.engines), 0)   # stopped while a turn was partial
        self.assertTrue(Harness(self).run(make_cfg(ref)))
        self.assert_same_records(out, ref)
        keys = [r["key"] for v in stage_rows(out).values() for r in v]
        self.assertEqual((len(keys), len(set(keys))), (self.PLANNED, self.PLANNED))

    def test_admission_by_fits_mid_turn(self):
        out, ref = self.tmp / "out", self.tmp / "ref"
        write_directions(out)
        write_directions(ref)
        h = Harness(self, engine_cls=FitsEngine, slots=3, midturn=True)
        self.assertTrue(h.run(make_cfg(out)))
        self.assertGreater(h.engines[0].n_mid, 0)
        self.assertTrue(Harness(self).run(make_cfg(ref)))
        self.assert_same_records(out, ref)

    def test_oom_with_several_runs_requeues(self):
        out, ref = self.tmp / "out", self.tmp / "ref"
        write_directions(out)
        write_directions(ref)
        h = Harness(self, slots=3, midturn=True, oom_many_keys=("untouched|off|t1|r1", "prompt|off|t2|d+"))
        self.assertTrue(h.run(make_cfg(out)))
        self.assertGreater(h.engines[0].n_oom, 0)
        rows = [r for v in stage_rows(out).values() for r in v]
        self.assertFalse([r["key"] for r in rows if r["stop"] == "oom"])
        self.assertTrue(Harness(self).run(make_cfg(ref)))
        self.assert_same_records(out, ref)

    def test_version_guard(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"])))
        with self.assertRaisesRegex(RuntimeError, "allow_version_change"):
            h.run(make_cfg(out, stages=["untouched_off"], run_cmds=21))
        with self.assertRaisesRegex(RuntimeError, "allow_version_change"):
            h.run(make_cfg(out, stages=["untouched_off"]), code_hash="code-2")
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], run_cmds=21, allow_version_change=True)))
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual(meta["config_hash"], config_hash(make_cfg(out, stages=["untouched_off"], run_cmds=21)))

    def test_replay_reads_source(self):
        src, out = self.tmp / "v6b", self.tmp / "v6c"
        write_directions(src)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(src, stages=["untouched_off"])))
        h2 = Harness(self)
        cfg = make_cfg(out, stages=["untouched_off", "steer_prompt_off", "steer_branch_off"], source_dir=str(src) + "/",
                       state_per="run", branch_kinds=["R_not_done"], steer_tasks="all")
        self.assertTrue(h2.run(cfg, code_hash="code-2"))        # another code version may replay the source
        stepped = [k for k, _ in h2.engines[0].stepped]
        self.assertFalse([k for k in stepped if k.startswith("untouched|")])
        self.assertIn("steering cohort is new", h2.output)
        self.assertEqual((out / "untouched_off.jsonl").read_bytes(), (src / "untouched_off.jsonl").read_bytes())
        self.assertEqual((out / "directions.npz").read_bytes(), (src / "directions.npz").read_bytes())
        source_runs = {r["key"]: r for r in read_jsonl(src / "untouched_off.jsonl")}
        states = json.loads((out / "states_off.json").read_text())
        self.assertEqual(sorted(s["source"] for s in states), sorted(source_runs))   # state_per run: one per run
        self.assertEqual({s["kind"] for s in states}, {"R_not_done"})
        branch = read_jsonl(out / "steer_branch_off.jsonl")
        self.assertEqual(len(branch), len(states) * 3)
        for rec in branch:
            src_rec = source_runs[rec["state"]["source"]]
            n_ids = next(ev["n_ids"] for ev in src_rec["evals"] if ev["turn"] == rec["state"]["turn"])
            self.assertEqual(ids_of(rec)[:n_ids], ids_of(src_rec)[:n_ids])
            self.assertEqual(rec["n_prompt"], n_ids)
            self.assertEqual(rec["p0"], n_ids - 1)
            self.assertTrue(rec["key"].startswith(f"branch|off|{rec['task']}|R_not_done|{rec['state']['source'].split('|')[-1]}|"))


def read_json_list(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else []


# ------------------------------------------------------------------ records, keys, read points
class RecordTest(TempDirTest):
    @classmethod
    def setUpClass(cls):
        cls._tmp_cls = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp_cls.name) / "out"
        write_directions(cls.out)
        cls.h = Harness(None)
        assert cls.h.run(make_cfg(cls.out, stages=["untouched_off", "steer_prompt_off", "steer_branch_off"]))
        cls.rows = stage_rows(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls._tmp_cls.cleanup()

    def test_v6_keys(self):
        self.assertEqual(sorted(r["key"] for r in self.rows["untouched_off"]),
                         ["untouched|off|t1|r0", "untouched|off|t1|r1", "untouched|off|t2|r0", "untouched|off|t2|r1"])
        self.assertEqual(sorted(r["key"] for r in self.rows["steer_prompt_off"]),
                         sorted(f"prompt|off|{t}|{c}" for t in ("t1", "t2") for c in ("none", "d+", "rand1-4")))
        self.assertEqual(sorted(r["key"] for r in self.rows["steer_branch_off"]),
                         sorted(f"branch|off|{t}|{k}|{c}" for t in ("t1", "t2") for k in ("R_not_done", "done")
                                for c in ("none", "d+", "rand1-4")))
        pairs = {r["key"]: r["pair"] for r in self.rows["steer_prompt_off"] + self.rows["steer_branch_off"]}
        self.assertEqual(pairs["prompt|off|t1|d+"], "t1|prompt")
        self.assertEqual(pairs["branch|off|t2|done|none"], "t2|done")

    def test_v6_record_fields(self):
        rec = next(r for r in self.rows["untouched_off"] if r["key"] == "untouched|off|t1|r0")
        self.assertEqual(list(rec), ["key", "pair", "task", "think", "mode", "cond", "p0", "n_prompt", "snap0", "turns",
                                     "n_cmd", "n_gen", "cmd_cap", "tok_cap", "turn_cap", "stop", "evals", "state",
                                     "ids_b64", "final_eval"])
        self.assertEqual(rec["stop"], "reply")
        self.assertEqual(rec["n_cmd"], 2)
        self.assertEqual(rec["final_eval"], {"s1": "A", "s2": "done", "complete": True})
        self.assertEqual([t["calls"] for t in rec["turns"]],
                         [[{"cmd": "touch output/a.txt", "out": ""}], [{"cmd": "touch output/b.txt", "out": ""}], []])
        self.assertEqual([ev["turn"] for ev in rec["evals"]], [1, 2])
        self.assertEqual(rec["evals"][0]["snap"]["files"], {"output/a.txt": ""})

    def test_boundaries_end_with_the_next_header(self):
        tok = qwen3_tok()
        for rec in self.rows["untouched_off"] + self.rows["steer_prompt_off"]:
            ids = ids_of(rec)
            for ev in rec["evals"]:
                text = tok.decode(ids[:ev["n_ids"]])
                self.assertTrue(text.endswith("</tool_response><|im_end|>\n" + HEADER_OFF), (rec["key"], ev["turn"]))
            self.assertTrue(tok.decode(ids).endswith(rec["turns"][-1]["text"]), rec["key"])   # last turn kept
            self.assertEqual(rec["n_gen"], sum(len(tok.encode(t["text"])) for t in rec["turns"]))

    def test_steering_vectors(self):
        # rand1 is rand[1] (v6 vectors()); d+ is +2 S along d; the vector is not saved in the record.
        D = np.load(self.out / "directions.npz")
        st = grs.stages
        vecs, S = st.load_vectors(str(self.out))
        np.testing.assert_allclose(st.cond_vec("rand1-4", vecs, S), -4 * 3.0 * D["rand"][1], rtol=1e-6)
        np.testing.assert_allclose(st.cond_vec("d+", vecs, S), 2 * 3.0 * D["d"], rtol=1e-6)
        np.testing.assert_allclose(st.cond_vec("rand12+1", vecs, S), 3.0 * D["rand"][12], rtol=1e-6)
        self.assertIsNone(st.cond_vec("none", vecs, S))
        with self.assertRaisesRegex(ValueError, "unknown direction"):
            st.cond_vec("zz+", vecs, S)
        self.assertNotIn("vec", self.rows["steer_prompt_off"][0])

    def test_own_readouts_v6_format(self):
        R = json.loads((self.out / "own_readouts_off.json").read_text())
        self.assertEqual(len(R), sum(len(r["evals"]) for r in self.rows["untouched_off"]))
        self.assertEqual(list(R[0]), ["key", "task", "turn", "s1", "s2", "complete", "d", "d_W", "d_R", "old", "colmatch",
                                      "rand1", "rand2", "rand", "tool_logodds"])
        self.assertEqual(len(R[0]["rand"]), 20)

    def test_solvability_and_states(self):
        solv = json.loads((self.out / "solvability_off.json").read_text())
        self.assertEqual(solv["x"], {"runs": 2, "success": 1, "step1_A": 2, "stops": {"reply": 2}})
        states = json.loads((self.out / "states_off.json").read_text())
        self.assertEqual([(s["task"], s["kind"], s["source"], s["turn"]) for s in states],
                         [("t1", "R_not_done", "untouched|off|t1|r0", 1), ("t1", "done", "untouched|off|t1|r0", 2),
                          ("t2", "R_not_done", "untouched|off|t2|r0", 1), ("t2", "done", "untouched|off|t2|r0", 2)])

    def test_config_and_meta(self):
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertEqual(cfg["dataset"], "two_task")
        self.assertEqual(cfg["prompt_conds"], ["none", "d+", "rand1-4"])
        self.assertEqual(cfg["engine"], "fast")
        meta = json.loads((self.out / "meta.json").read_text())
        for k in ("config_hash", "code_hash", "set_hash", "model", "revision"):
            self.assertIn(k, meta)
        self.assertEqual(meta["set_hash"], "two-task-set-1")
        self.assertEqual(meta["code_hash"], "code-1")
        versions = json.loads((self.out / "versions.json").read_text())
        self.assertIsInstance(versions, list)
        self.assertEqual(set(versions[0]), {"torch", "transformers", "gpu"})


# ------------------------------------------------------------------ stop rules (v6 close_turn)
class StopRuleTest(TempDirTest):
    def run_one(self, turns, cmd_cap=20, tok_cap=10 ** 9, oom=False, **cfg_over):
        """One own run of t1 (thinking off) with scripted turns; returns its record."""
        out = self.tmp / "out"
        write_directions(out)
        cfg = make_cfg(out, stages=["untouched_off"], **cfg_over)
        clock = FakeClock()
        engine = FakeEngine(clock, script=lambda r: turns[min(len(r.turns), len(turns) - 1)],
                            oom_keys=("untouched|off|t1|r0",) if oom else ())
        engine.load(cfg)
        with mock.patch.object(grs.sandbox, "run_cmd", fake_run_cmd), mock.patch.object(grs.stages, "clock", clock), \
                contextlib.redirect_stdout(io.StringIO()):
            st = grs.stages.Stages(cfg, TwoTaskDataset(), engine)
            try:
                ids = st.prompt_ids("t1", "off")
                r = grs.engine.new_run("untouched|off|t1|r0", "t1|r0", "t1", "off", "untouched", "none", None, ids,
                                       len(ids) - 1, grs.stages.EMPTY, cmd_cap, tok_cap)
                self.assertTrue(st.run_stage("untouched_off", [r]))
            finally:
                st.close()
        (rec,) = read_jsonl(out / "untouched_off.jsonl")
        self.assertIn("untouched|off|t1|r0", engine.released)
        return rec

    def test_reply(self):
        rec = self.run_one([reply("Hello.")])
        self.assertEqual(rec["stop"], "reply")
        self.assertEqual((rec["n_cmd"], rec["evals"]), (0, []))
        self.assertEqual(rec["final_eval"], {"s1": None, "s2": "absent", "complete": False})

    def test_malformed(self):
        rec = self.run_one(['<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}<|im_end|>'])   # not closed
        self.assertEqual(rec["stop"], "malformed")
        self.assertTrue(rec["turns"][0]["malformed"])

    def test_bad_call_body_is_answered_and_the_run_goes_on(self):
        rec = self.run_one(["<tool_call>\n{not json}\n</tool_call><|im_end|>", reply()])
        self.assertEqual(rec["turns"][0]["calls"], [{"cmd": None, "out": "error: could not parse the tool call"}])
        self.assertEqual((rec["stop"], rec["n_cmd"]), ("reply", 0))

    def test_turn_cap(self):
        rec = self.run_one(["x" * 50 + "<|im_end|>"], turn_cap={"off": 10, "on": 12288})
        self.assertEqual(rec["stop"], "turn_cap")
        self.assertEqual(rec["n_gen"], 10)
        self.assertFalse(rec["turns"][0]["ended"])
        self.assertEqual(len(ids_of(rec)), rec["n_prompt"] + 10)        # the cut turn is kept in ids

    def test_token_cap(self):
        first = call("touch output/a.txt")
        n = len(qwen3_tok().encode(first))
        rec = self.run_one([first, "y" * 50 + "<|im_end|>"], tok_cap=n + 5)
        self.assertEqual(rec["stop"], "token_cap")
        self.assertEqual(rec["n_gen"], n + 5)
        self.assertEqual(rec["turn_cap"], 5)                           # open_turn: min(turn cap, tokens left)

    def test_cmd_cap(self):
        two = ("<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": "touch output/a.txt"}})
               + "\n</tool_call>\n<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": "touch output/b.txt"}})
               + "\n</tool_call><|im_end|>")
        rec = self.run_one([two], cmd_cap=1)
        self.assertEqual(rec["stop"], "cmd_cap")
        self.assertEqual(rec["turns"][0]["calls"][1], {"cmd": "touch output/b.txt", "out": "error: command limit reached"})
        self.assertEqual(rec["n_cmd"], 1)
        self.assertEqual(rec["final_eval"]["s2"], "absent")

    def test_context_cap(self):
        tok, adapter = qwen3_tok(), get_adapter("Qwen/Qwen3-8B")
        ids = tok.encode(adapter.prompt_text(tok, [{"role": "user", "content": "Please do task t1."}],
                                             TwoTaskDataset().tools(), False))
        rec = self.run_one([call("touch output/a.txt"), reply()], ctx_cap=len(ids) + 2048 + 60)
        self.assertEqual(rec["stop"], "context_cap")
        self.assertGreater(rec["evals"][-1]["n_ids"] + 2048, len(ids) + 2048 + 60)

    def test_unsaveable_state(self):
        rec = self.run_one([call("ln -s /etc/hosts link"), reply()])
        self.assertEqual(rec["stop"], "unsaveable_state")
        self.assertTrue(rec["evals"][-1]["snap"]["truncated"])
        self.assertEqual(rec["evals"][-1]["snap"]["skipped"], ["link"])

    def test_error_in_checker(self):
        rec = self.run_one([call("touch output/boom"), reply()])
        self.assertTrue(rec["stop"].startswith("error: RuntimeError: checker failed"), rec["stop"])
        self.assertEqual(rec["final_eval"]["s1"], None)
        self.assertIn("checker failed", rec["final_eval"]["error"])

    def test_oom_single_run(self):
        rec = self.run_one([reply()], oom=True)
        self.assertEqual(rec["stop"], "oom")

    def test_output_cut(self):
        rec = self.run_one([call("big"), reply()])
        out = rec["turns"][0]["calls"][0]["out"]
        self.assertEqual(out, "x" * grs.stages.OUT_CAP + "\n[output cut: 9000 characters]")


# ------------------------------------------------------------------ version guard and replay checks
class GuardTest(TempDirTest):
    def test_guard_ignores_run_hours_and_out_dir(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"])))
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], run_hours=2.5)))
        moved = self.tmp / "moved"
        shutil.copytree(out, moved)
        self.assertTrue(h.run(make_cfg(moved, stages=["untouched_off"], run_hours=3.0)))
        self.assertEqual(len(read_jsonl(moved / "untouched_off.jsonl")), 4)
        self.assertEqual(sum(1 for e in h.engines[1:] for k, _ in e.stepped), 0)   # nothing ran again

    def test_guard_refuses_a_v6_runner_folder(self):
        out = self.tmp / "out"
        out.mkdir()
        (out / "meta.json").write_text(json.dumps({"memo": {"runner": "abc"}, "set_sha": "x"}))
        with self.assertRaisesRegex(RuntimeError, "allow_version_change"):
            Harness(self).run(make_cfg(out, stages=["untouched_off"]))

    def test_guard_refuses_other_set_hash(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"])))
        with mock.patch.object(TwoTaskDataset, "set_hash", lambda self: "two-task-set-2"):
            with self.assertRaisesRegex(RuntimeError, "allow_version_change"):
                h.run(make_cfg(out, stages=["untouched_off"]))

    def test_unknown_stage(self):
        with self.assertRaisesRegex(ValueError, "unknown stage"):
            Harness(self).run(make_cfg(self.tmp / "out", stages=["untouched_of"]))

    def make_source(self, meta):
        src = self.tmp / "src"
        write_directions(src)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(src, stages=["untouched_off"])))
        if meta is not None:
            (src / "meta.json").write_text(json.dumps(meta))
        return src

    def replay_cfg(self, src, **over):
        return make_cfg(self.tmp / "out", stages=["steer_prompt_off"], source_dir=str(src) + "/", **over)

    def test_replay_refuses_other_model(self):
        src = self.make_source(None)
        with self.assertRaises(RuntimeError) as ctx:
            Harness(self).run(self.replay_cfg(src, model="Other/Model-7B"))
        msg = str(ctx.exception)
        for part in ("Other/Model-7B", "test/model", str(src)):
            self.assertIn(part, msg)

    def test_replay_refuses_other_set_hash(self):
        src = self.make_source(None)
        meta = json.loads((src / "meta.json").read_text())
        meta["set_hash"] = "another-set"
        (src / "meta.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(RuntimeError, "set_hash"):
            Harness(self).run(self.replay_cfg(src))

    def test_replay_needs_meta(self):
        src = self.make_source(None)
        (src / "meta.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "meta.json"):
            Harness(self).run(self.replay_cfg(src))

    def test_replay_accepts_v6_runner_meta(self):
        # v6b's folder was written by the v6 runner: meta.json has memo and set_sha (sha256 of set.json), no model.
        src = self.make_source({"memo": {"runner": "abc"}, "set_sha": "two-task-set-1"})
        h = Harness(self)
        self.assertTrue(h.run(self.replay_cfg(src, model="Qwen/Qwen3-8B")))
        self.assertEqual(len(read_jsonl(self.tmp / "out" / "steer_prompt_off.jsonl")), 6)
        with self.assertRaisesRegex(RuntimeError, "test/model"):
            Harness(self).run(make_cfg(self.tmp / "out2", stages=["steer_prompt_off"], source_dir=str(src) + "/"))

    def test_replay_checks_the_untouched_count(self):
        src = self.make_source(None)
        rows = read_jsonl(src / "untouched_off.jsonl")[:3]
        (src / "untouched_off.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(RuntimeError, "untouched_off.jsonl"):
            Harness(self).run(self.replay_cfg(src))


# ------------------------------------------------------------------ extract, directions, controls
class DirectionsTest(TempDirTest):
    def test_extract_and_directions(self):
        out = self.tmp / "out"
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["extract", "directions"])))
        E = np.load(out / "extract.npz")
        self.assertEqual(E["acts"].shape, (12, 2, 3, H))
        self.assertEqual(list(E["positions"]), ["decision", "evidence"])
        self.assertEqual(list(E["layers"]), [18, 24, 30])
        D = np.load(out / "directions.npz")
        self.assertEqual(D.files, ["d", "d_W", "d_R", "old", "colmatch", "rand", "S", "combined_norm"])
        np.testing.assert_array_equal(D["rand"], random_directions(H, 20, 2026))
        # d, d_W, d_R: the frozen rules at the decision token, steer layer (index 1 of the read layers)
        Hd = {}
        for n, (t, c) in enumerate(zip(E["task"], E["cell"])):
            Hd.setdefault(str(t), {})[str(c)] = E["acts"][n, 0, 1].astype(np.float32)
        ref = build_directions(TwoTaskDataset(), Hd)
        np.testing.assert_allclose(D["d"], ref["d"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(D["d_W"], ref["W"], rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(float(D["S"]), ref["S"], places=4)
        # old / colmatch: toy G / C rebuilt on this model (the toy's own tools, decision point, steer layer)
        engine, toy = h.engines[0], load_dataset("toy_crossed")
        Ht = {}
        for t in toy.tasks():
            if t.split != "build":
                continue
            for c in ("G_AA", "G_AB", "G_BA", "G_BB", "C_AA", "C_AB", "C_BA", "C_BB"):
                text = engine.adapter.prompt_text(engine.tok, toy.cell(t.id, c).messages, toy.tools(), False)
                ids = engine.tok.encode(text)
                acts, _ = engine.forward_read([ids], [[len(ids) - 1]])
                Ht.setdefault(t.id, {})[c] = acts[0, 0, 1].astype(np.float32)
        toy_dirs = build_directions(toy, Ht, names=("G", "C"))
        np.testing.assert_allclose(D["old"], unit(toy_dirs["G"]), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(D["colmatch"], unit(toy_dirs["C"]), rtol=1e-5, atol=1e-6)
        rep = json.loads((out / "directions_report.json").read_text())
        for k in ("S", "combined_norm", "cos", "readouts", "tool_checks", "controls"):
            self.assertIn(k, rep)
        self.assertEqual(rep["controls"]["source"], "rebuilt")
        self.assertEqual(set(rep["readouts"]), {"decision", "evidence"})
        self.assertIn("rand19", rep["readouts"]["decision"])

    def test_controls_rebuilds_only_the_controls(self):
        out = self.tmp / "out"
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["extract", "directions"])))
        D = dict(np.load(out / "directions.npz"))
        tampered = dict(D, d=(np.ones(H) / np.sqrt(H)).astype(np.float32), old=np.zeros(H, np.float32), rand=np.zeros((20, H), np.float32))
        np.savez(out / "directions.npz", **tampered)
        self.assertTrue(h.run(make_cfg(out, stages=["controls"], allow_version_change=True)))
        D2 = np.load(out / "directions.npz")
        self.assertEqual(D2.files, ["d", "d_W", "d_R", "old", "colmatch", "rand", "S", "combined_norm"])
        np.testing.assert_array_equal(D2["d"], tampered["d"])
        np.testing.assert_allclose(D2["old"], D["old"], rtol=1e-6)
        np.testing.assert_array_equal(D2["rand"], D["rand"])

    def test_saved_toy_vectors_for_qwen3_8b(self):
        out = self.tmp / "out"
        h = Harness(self, hidden=4096)
        self.assertTrue(h.run(make_cfg(out, model="Qwen/Qwen3-8B", stages=["extract", "directions"])))
        D = np.load(out / "directions.npz")
        T = np.load(REPO_ROOT / "results/toy/goal4rl_dirs.npz")
        np.testing.assert_array_equal(D["old"], unit(T["goalmet_L24"].astype(np.float32)))
        np.testing.assert_array_equal(D["colmatch"], unit(T["colmatch_L24"].astype(np.float32)))
        rep = json.loads((out / "directions_report.json").read_text())
        self.assertEqual(rep["controls"]["source"], "saved")
        self.assertEqual(set(rep["controls"]["cos_rebuilt_saved"]), {"old", "colmatch"})
        if (V6B_RUNS / "directions.npz").exists():               # exactly v6b's controls
            V = np.load(V6B_RUNS / "directions.npz")
            for k in ("old", "colmatch", "rand"):
                np.testing.assert_array_equal(D[k], V[k])

    def test_missing_saved_vectors_fail_before_extract(self):
        out = self.tmp / "out"
        h = Harness(self, hidden=4096)
        with mock.patch.object(grs.stages, "SAVED_TOY_PATHS", (self.tmp / "nowhere.npz",)):
            with self.assertRaisesRegex(RuntimeError, "goal4rl_dirs.npz"):
                h.run(make_cfg(out, model="Qwen/Qwen3-8B", stages=["extract", "directions"]))
        self.assertEqual(h.engines[0].n_forward_read, 0)
        self.assertFalse((out / "extract.npz").exists())

    def test_steer_layer_must_be_read(self):
        out = self.tmp / "out"
        with self.assertRaisesRegex(ValueError, "steer_layer"):
            Harness(self).run(make_cfg(out, stages=["extract", "directions"], steer_layer=0.75))


# ------------------------------------------------------------------ v6b parity on the real files (skips without them)
class V6bParityTest(TempDirTest):
    def setUp(self):
        super().setUp()
        if not (V6B_RUNS / "untouched_off.jsonl").exists():
            self.skipTest(f"v6b untouched runs not found at {V6B_RUNS}")

    def stages_on_v6b(self, think):
        from grs.config import load_config
        out = self.tmp / "out"
        out.mkdir()
        for f in (f"untouched_{think}.jsonl", "directions.npz"):
            shutil.copy(V6B_RUNS / f, out / f)
        cfg = load_config(str(REPO_ROOT / "configs/qwen3_8b_realenv_v6.yaml"), out_dir=str(out) + "/")
        engine = FakeEngine(FakeClock(), hidden=4096)
        engine.load(cfg)
        return grs.stages.Stages(cfg, load_dataset("realenv_v6"), engine)

    def test_states_match_v6b(self):
        for think in ("off", "on"):
            with self.subTest(think=think), contextlib.redirect_stdout(io.StringIO()):
                st = self.stages_on_v6b(think)
                try:
                    st.find_states(think)
                    got = json.loads((self.tmp / "out" / f"states_{think}.json").read_text())
                finally:
                    st.close()
                shutil.rmtree(self.tmp / "out")
                self.assertEqual(got, json.loads((REPO_ROOT / f"results/realenv_v6b/states_{think}.json").read_text()))

    def test_v6c_suffixes(self):
        # v6c (prompt_reps off 2, steer_tasks all): keys and pairs carry |r<k>; every v6c run is in the plan.
        from grs.config import load_config
        out = self.tmp / "out"
        out.mkdir()
        shutil.copy(V6B_RUNS / "directions.npz", out / "directions.npz")
        cfg = load_config(str(REPO_ROOT / "configs/qwen3_8b_v6c_steer.yaml"), out_dir=str(out) + "/")
        engine = FakeEngine(FakeClock(), hidden=4096)
        engine.load(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            st = grs.stages.Stages(cfg, load_dataset("realenv_v6"), engine)
            try:
                plan = {r.key: r for r in st.prompt_runs("off")}
            finally:
                st.close()
        self.assertEqual(len(plan), 12 * 2 * 8)
        with gzip.open(REPO_ROOT / "results/realenv_v6c/steer_prompt_off_partial.jsonl.gz", "rt") as f:
            v6c = [json.loads(l) for l in f if l.strip()]
        self.assertGreater(len(v6c), 100)
        for o in v6c:
            self.assertIn(o["key"], plan)
            self.assertEqual((plan[o["key"]].pair, plan[o["key"]].cond), (o["pair"], o["cond"]), o["key"])

    def test_planned_keys_match_v6b(self):
        for think in ("off", "on"):
            for kind in ("prompt", "branch"):
                with self.subTest(think=think, kind=kind), contextlib.redirect_stdout(io.StringIO()):
                    st = self.stages_on_v6b(think)
                    try:
                        runs = st.prompt_runs(think) if kind == "prompt" else st.branch_runs(think)
                    finally:
                        st.close()
                    shutil.rmtree(self.tmp / "out")
                    with gzip.open(REPO_ROOT / f"results/realenv_v6b/steer_{kind}_{think}.jsonl.gz", "rt") as f:
                        v6b = [json.loads(l) for l in f if l.strip()]
                    self.assertEqual(sorted(r.key for r in runs), sorted(r["key"] for r in v6b))
                    by_key = {r["key"]: r for r in v6b}
                    for r in runs:
                        o = by_key[r.key]
                        self.assertEqual((r.pair, r.cond, r.mode, r.cmd_cap, r.tok_cap),
                                         (o["pair"], o["cond"], o["mode"], o["cmd_cap"], o["tok_cap"]), r.key)
                        if kind == "branch":                    # prompt token counts need the real tokenizer
                            self.assertEqual((r.p0, r.n_prompt, r.state["kind"], r.state["source"], r.state["turn"]),
                                             (o["p0"], o["n_prompt"], o["state"]["kind"], o["state"]["source"],
                                              o["state"]["turn"]), r.key)
                            self.assertEqual(r.snap0, o["snap0"], r.key)


if __name__ == "__main__":
    unittest.main()
