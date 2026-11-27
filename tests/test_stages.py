"""Stages and driver (grs/stages.py, grs/run.py) with a fake engine: scripted turns per run key, no model weights.

The fake engine keeps the engine contract (a run goes to step() only with unread tokens: new, or after extend(); never
after release(); admission by fits(runs), here at most `slots` runs holding a cache) and counts time on a fake clock (one second per step), so a tiny
run_hours stops a stage after a known number of steps. Commands run in a fake sandbox (touch / ln -s / big output).
"""

import base64
import collections
import contextlib
import copy
import errno
import gzip
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

import grs.engine
import grs.io
import grs.lease
import grs.sandbox
import grs.stages
from grs import snapshot as snap_mod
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
FAKE_SHA = "0" * 39 + "1"                               # the commit the fake engine "loads" by default
V6_REV = "b968826d9c46dd6066d109eabc6255188de91218"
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
    if words[:1] == ["slow"]:                           # a command still running when the stage fails
        time.sleep(0.4)
        try:
            Path(run_dir, "output", "slow.txt").write_text("done")
            SLOW_WRITES.append(True)
        except OSError:
            SLOW_WRITES.append(False)
        return "slow done", 0
    return f"ran {cmd}", 0


SLOW_WRITES = []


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
                 oom_many_keys=(), fail_extend=(), fail_step=None, commit=FAKE_SHA):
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
        self.fail_extend = set(fail_extend)               # (key, turn index): extend() raises once there
        self.fail_step, self.n_step = fail_step, 0        # fail_step: the step call (1-based) that raises
        self.model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=commit))

    def setup(self, model, **kw):                         # as the reference engine set up on the loaded model
        self.setup_model, self.n_read = model, len(kw["read_layers"])

    def detach(self):
        self.detached = True

    def fits(self, runs):
        """Admission (task 6 interface): at most `slots` runs at once."""
        assert len({r.key for r in runs}) == len(runs)
        return len(runs) <= self.slots

    def load(self, cfg):
        self.loaded = cfg
        self.n_read = len(cfg.read_layers)

    def forward_read(self, seqs, positions, logodds_at=None):
        """Activations from the tokens up to each position; the log-odds from the tokens up to logodds_at[n] (default:
        the first listed position), so they depend on the position asked for."""
        self.n_forward_read += 1
        self.logodds_at = [p[0] for p in positions] if logodds_at is None else list(logodds_at)
        acts = np.zeros((len(seqs), len(positions[0]), self.n_read, self.hidden), np.float16)
        lo = np.zeros(len(seqs), np.float32)
        for n, (s, pos) in enumerate(zip(seqs, positions)):
            for j, p in enumerate(pos):
                seed = hash(tuple(s[:p + 1])) % (2 ** 32)
                v = np.random.default_rng(seed).normal(size=self.hidden)
                for li in range(self.n_read):
                    acts[n, j, li] = v + li
            lo[n] = (sum(s[:self.logodds_at[n] + 1]) % 1000) / 100.0
        return acts, lo

    def step(self, runs, waiting=0):
        self.clock.t += 1.0
        self.n_step += 1
        if self.n_step == self.fail_step:
            raise RuntimeError("engine failed (fake)")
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
        if (run.key, len(run.turns) - 1) in self.fail_extend:
            self.fail_extend.discard((run.key, len(run.turns) - 1))
            raise RuntimeError(f"extend failed (fake): {run.key}")
        run.ids = run.ids + run.partial + [int(t) for t in token_ids]
        run.partial = []
        self.need_extend.discard(run.key)

    def release(self, run):
        self.released_mid_turn += bool(run.partial)
        self.released.add(run.key)
        self.held.discard(run.key)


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

    def __init__(self, test, engine_cls=None, parity_ok=True, real_run_parity=False, **engine_kw):
        self.test, self.engine_kw, self.engines = test, engine_kw, []
        self.engine_cls = engine_cls or FakeEngine
        self.clock = FakeClock()
        self.parity_ok, self.parity_calls, self.real_run_parity = parity_ok, 0, real_run_parity
        self.parity_inputs = []

    def fake_parity_check(self, fast, ref, prompts, suffix, d, S, **kw):
        """Stands in for grs.run.parity_check when run_parity itself runs (its inputs are recorded)."""
        self.parity_calls += 1
        self.parity_inputs.append(dict(fast=fast, ref=ref, prompts=prompts, suffix=suffix, d=d, S=S))
        return self.parity_ok, dict(nonfinite=0, lp=0.001, token=0.001, tv=0.0, top1_disagree=0.0, positions=4)

    def fake_parity(self, cfg, eng, dataset, log):
        """Stands in for grs.run.run_parity (the real check needs a model; parity_check is tested on a tiny one)."""
        self.parity_calls += 1
        return self.parity_ok, dict(lp=0.001 if self.parity_ok else 0.9, positions=4, fake=True)

    def fake_startup_check(self, ro_paths=(), mode="auto"):
        self.ro_paths, self.sandbox_mode = list(ro_paths), mode
        return "probe ok", "fake"

    def make_engine(self, name):
        e = self.engine_cls(self.clock, **self.engine_kw)
        self.engines.append(e)
        return e

    def run(self, cfg, code_hash="code-1", quiet=True):
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(grs.sandbox, "startup_check", self.fake_startup_check))
            stack.enter_context(mock.patch.object(grs.sandbox, "run_cmd", fake_run_cmd))
            stack.enter_context(mock.patch.object(grs.engine, "get_engine", self.make_engine))
            stack.enter_context(mock.patch.dict(DATASETS, {"two_task": TwoTaskDataset}))
            stack.enter_context(mock.patch.object(grs.stages, "clock", self.clock))
            stack.enter_context(mock.patch.object(grs.lease, "sleep", lambda s: None))   # no 2 s lease read-back wait
            if self.real_run_parity:
                stack.enter_context(mock.patch.object(grs_run, "parity_check", self.fake_parity_check))
            else:
                stack.enter_context(mock.patch.object(grs_run, "run_parity", self.fake_parity))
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
        # Admission by fits(runs): runs in their tools count as admitted.
        out, ref = self.tmp / "out", self.tmp / "ref"
        write_directions(out)
        write_directions(ref)
        h = Harness(self, slots=3)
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
        h = Harness(self, slots=3, midturn=True)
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
        first = json.loads((out / "meta.json").read_text())
        self.assertNotIn("earlier", first)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], run_cmds=21, allow_version_change=True)))
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual(meta["config_hash"], config_hash(make_cfg(out, stages=["untouched_off"], run_cmds=21)))
        self.assertEqual(meta["earlier"], [first])
        # A normal resume with the new settings keeps the history.
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], run_cmds=21)))
        self.assertEqual(json.loads((out / "meta.json").read_text())["earlier"], [first])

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
        # It is mapped to Qwen/Qwen3-8B at b968826d... with steer layer 24.
        src = self.make_source({"memo": {"runner": "abc"}, "set_sha": "two-task-set-1"})
        h = Harness(self, commit=V6_REV)
        self.assertTrue(h.run(self.replay_cfg(src, model="Qwen/Qwen3-8B", revision=V6_REV)))
        self.assertEqual(json.loads((self.tmp / "out" / "source.json").read_text())["revision_resolved"], V6_REV)
        self.assertEqual(len(read_jsonl(self.tmp / "out" / "steer_prompt_off.jsonl")), 6)
        with self.assertRaisesRegex(RuntimeError, "test/model"):
            Harness(self).run(make_cfg(self.tmp / "out2", stages=["steer_prompt_off"], source_dir=str(src) + "/"))

    def replay_out(self):
        return self.tmp / "out"

    def assert_nothing_published(self):
        out = self.replay_out()
        for f in ("source.json", "untouched_off.jsonl", "directions.npz", "solvability_off.json"):
            self.assertFalse((out / f).exists(), f)

    def rewrite_rows(self, path, rows):
        Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_replay_refuses_duplicate_keys_with_the_right_count(self):
        src = self.make_source(None)
        rows = read_jsonl(src / "untouched_off.jsonl")
        rows[-1] = copy.deepcopy(rows[0])                       # 4 rows, one key twice, one missing
        self.rewrite_rows(src / "untouched_off.jsonl", rows)
        with self.assertRaisesRegex(RuntimeError, "duplicated .*missing"):
            Harness(self).run(self.replay_cfg(src))
        self.assert_nothing_published()

    def test_replay_refuses_unexpected_keys(self):
        src = self.make_source(None)
        rows = read_jsonl(src / "untouched_off.jsonl")
        rows[0]["key"] = "untouched|off|t3|r0"
        self.rewrite_rows(src / "untouched_off.jsonl", rows)
        with self.assertRaisesRegex(RuntimeError, "unexpected \\['untouched\\|off\\|t3\\|r0'\\]"):
            Harness(self).run(self.replay_cfg(src))
        self.assert_nothing_published()

    def test_replay_refuses_an_unterminated_source_and_leaves_it(self):
        src = self.make_source(None)
        path = src / "untouched_off.jsonl"
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
        before = path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "no newline"):
            Harness(self).run(self.replay_cfg(src))
        self.assertEqual(path.read_bytes(), before)
        self.assert_nothing_published()

    def test_replay_refuses_directions_without_a_condition(self):
        src = self.make_source(None)
        with self.assertRaisesRegex(RuntimeError, "unknown direction 'zz'"):
            Harness(self).run(self.replay_cfg(src, prompt_conds=["none", "zz+"]))
        self.assert_nothing_published()

    def test_replay_publishes_the_bytes_it_checked(self):
        # Each source file is read once: bytes that change after the check (here: an unexpected key) are never published.
        src = self.make_source(None)
        original = (src / "untouched_off.jsonl").read_bytes()
        rows = read_jsonl(src / "untouched_off.jsonl")
        rows[0]["key"] = "untouched|off|t3|r0"
        replaced = "".join(json.dumps(r) + "\n" for r in rows).encode()
        real, reads = grs_run.read_bytes, collections.Counter()

        def reader(path):
            path = os.path.realpath(path)
            reads[path] += 1
            data = real(path)
            if path == os.path.realpath(src / "untouched_off.jsonl") and reads[path] == 1:
                Path(path).write_bytes(replaced)                  # the file changes right after the check's read
            return data
        with mock.patch.object(grs_run, "read_bytes", reader):
            self.assertTrue(Harness(self).run(self.replay_cfg(src)))
        out = self.replay_out()
        self.assertEqual((out / "untouched_off.jsonl").read_bytes(), original)
        rec = json.loads((out / "source.json").read_text())
        self.assertEqual(rec["files"]["untouched_off.jsonl"], hashlib.sha256(original).hexdigest())
        for f in ("meta.json", "directions.npz", "untouched_off.jsonl", "solvability_off.json"):
            self.assertEqual(reads[os.path.realpath(src / f)], 1, f)

    def test_replay_refuses_a_task_that_differs_from_its_key(self):
        src = self.make_source(None)
        rows = read_jsonl(src / "untouched_off.jsonl")
        rows[0]["task"] = "t2" if rows[0]["task"] == "t1" else "t1"
        self.rewrite_rows(src / "untouched_off.jsonl", rows)
        with self.assertRaisesRegex(RuntimeError, "task differs from the task in their key"):
            Harness(self).run(self.replay_cfg(src))
        self.assert_nothing_published()

    def test_replay_checks_conditions_of_the_configured_stages_only(self):
        src = self.make_source(None)
        # A prompt-only replay does not need a direction named only in branch_conds.
        self.assertTrue(Harness(self).run(self.replay_cfg(src, branch_conds=["none", "zz+"])))
        with self.assertRaisesRegex(RuntimeError, "unknown direction 'zz'"):
            Harness(self).run(make_cfg(self.tmp / "out3", stages=["steer_branch_off"], source_dir=str(src) + "/",
                                       branch_conds=["none", "zz+"]))

    def test_replay_writes_source_json_and_verifies_it(self):
        src = self.make_source(None)
        h = Harness(self)
        self.assertTrue(h.run(self.replay_cfg(src)))
        out = self.replay_out()
        rec = json.loads((out / "source.json").read_text())
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        self.assertEqual(set(rec["files"]), {"directions.npz", "untouched_off.jsonl", "solvability_off.json"})
        for f, digest in rec["files"].items():
            self.assertEqual(digest, sha(src / f))
            self.assertEqual(sha(out / f), digest)
        src_meta = json.loads((src / "meta.json").read_text())
        self.assertEqual((rec["model"], rec["set_hash"], rec["config_hash"], rec["code_hash"], rec["meta_sha256"]),
                         (src_meta["model"], src_meta["set_hash"], src_meta["config_hash"], src_meta["code_hash"],
                          sha(src / "meta.json")))
        self.assertFalse([p for p in os.listdir(out) if p.startswith(".replay_")])      # temp folder removed
        h2 = Harness(self)
        self.assertTrue(h2.run(self.replay_cfg(src)))                                 # retry: verified, reused
        self.assertIn("matches source.json", h2.output)

    def test_replay_refuses_a_changed_published_copy(self):
        src = self.make_source(None)
        self.assertTrue(Harness(self).run(self.replay_cfg(src)))
        path = self.replay_out() / "untouched_off.jsonl"
        rows = read_jsonl(path)
        rows[0]["stop"] = "edited"
        self.rewrite_rows(path, rows)
        with self.assertRaisesRegex(RuntimeError, "differs from the copy recorded in source.json"):
            Harness(self).run(self.replay_cfg(src))

    def test_replay_refuses_a_changed_source(self):
        src = self.make_source(None)
        self.assertTrue(Harness(self).run(self.replay_cfg(src)))
        rows = read_jsonl(src / "untouched_off.jsonl")
        rows[1]["stop"] = "edited"
        self.rewrite_rows(src / "untouched_off.jsonl", rows)
        with self.assertRaisesRegex(RuntimeError, "another source.*files"):
            Harness(self).run(self.replay_cfg(src))

    def test_replay_after_an_interrupted_publish(self):
        # A copy left without source.json is replaced only when it holds the source's bytes.
        src = self.make_source(None)
        out = self.replay_out()
        out.mkdir()
        shutil.copy(src / "untouched_off.jsonl", out / "untouched_off.jsonl")
        self.assertTrue(Harness(self).run(self.replay_cfg(src)))
        self.assertTrue((out / "source.json").exists())
        other = self.tmp / "out2"
        other.mkdir()
        (other / "untouched_off.jsonl").write_text('{"key": "something else"}\n')
        with self.assertRaisesRegex(RuntimeError, "is not a copy of"):
            Harness(self).run(make_cfg(other, stages=["steer_prompt_off"], source_dir=str(src) + "/"))
        self.assertFalse((other / "source.json").exists())

    def test_replay_publication_tolerates_unsupported_fsync(self):
        src = self.make_source(None)
        with mock.patch.object(grs.io.os, "fsync", side_effect=OSError(errno.ENOTSUP, "not supported")):
            self.assertTrue(Harness(self).run(self.replay_cfg(src)))
        self.assertTrue((self.replay_out() / "source.json").exists())
        other = self.tmp / "out_eio"
        with mock.patch.object(grs.io.os, "fsync", side_effect=OSError(errno.EIO, "I/O error")):
            with self.assertRaises(OSError):
                Harness(self).run(make_cfg(other, stages=["steer_prompt_off"], source_dir=str(src) + "/"))
        self.assertFalse((other / "source.json").exists())

    def test_replay_checks_the_untouched_count(self):
        src = self.make_source(None)
        rows = read_jsonl(src / "untouched_off.jsonl")[:3]
        (src / "untouched_off.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(RuntimeError, "untouched_off.jsonl"):
            Harness(self).run(self.replay_cfg(src))


# ------------------------------------------------------------------ startup parity check (fast vs reference)
class ParityGateTest(TempDirTest):
    def test_parity_fail_stops_before_any_stage(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self, parity_ok=False)
        with self.assertRaisesRegex(RuntimeError, "parity check FAILED.*no stage was run.*0.9"):
            h.run(make_cfg(out))
        self.assertEqual(h.parity_calls, 1)
        self.assertEqual(h.engines[0].stepped, [])
        self.assertEqual(h.engines[0].n_forward_read, 0)
        self.assertFalse([f for f in os.listdir(out) if f.endswith(".jsonl")])
        self.assertFalse((out / "meta.json").exists())

    def test_recorded_pass_is_not_run_again(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        short = make_cfg(out, stages=["untouched_off"], run_hours=(300 + 1.5 + 2.5) / 3600)
        self.assertFalse(h.run(short))
        self.assertEqual(h.parity_calls, 1)
        rec = json.loads((out / "meta.json").read_text())["parity"]
        self.assertEqual((rec["passed"], rec["code_hash"], rec["model"]), (True, "code-1", "test/model"))
        self.assertEqual(rec["metrics"]["positions"], 4)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"])))            # resume: the pass is recorded
        self.assertEqual(h.parity_calls, 1)
        self.assertEqual(json.loads((out / "meta.json").read_text())["parity"], rec)
        # Another code version (allowed) is checked again.
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], allow_version_change=True), code_hash="code-2"))
        self.assertEqual(h.parity_calls, 2)
        self.assertEqual(json.loads((out / "meta.json").read_text())["parity"]["code_hash"], "code-2")

    def test_skip_parity_and_reference_engine(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], skip_parity=True)))
        self.assertEqual(h.parity_calls, 0)
        self.assertEqual(json.loads((out / "meta.json").read_text())["parity"],
                         {"skipped": True, "code_hash": "code-1", "model": "test/model", "revision": None,
                          "commit": FAKE_SHA})
        out2 = self.tmp / "out2"
        write_directions(out2)
        self.assertTrue(h.run(make_cfg(out2, stages=["untouched_off"], engine="reference")))
        self.assertEqual(h.parity_calls, 0)                                         # the reference is the reference
        self.assertNotIn("parity", json.loads((out2 / "meta.json").read_text()))


class ParityKeyTest(TempDirTest):
    def test_pass_is_tied_to_revision_and_commit(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self, commit="sha-1")
        cfg = make_cfg(out, stages=["untouched_off"], revision="rev-a")
        self.assertTrue(h.run(cfg))
        rec = json.loads((out / "meta.json").read_text())["parity"]
        self.assertEqual((rec["model"], rec["revision"], rec["commit"]), ("test/model", "rev-a", "sha-1"))
        self.assertTrue(h.run(cfg))
        self.assertEqual(h.parity_calls, 1)                                      # same weights: reused
        h.engine_kw["commit"] = "sha-2"                                          # same revision name, other weights
        with self.assertRaisesRegex(RuntimeError, "commit sha-1 .* loaded commit sha-2.*allow_version_change"):
            h.run(cfg)                                                           # a resume never mixes weights
        self.assertEqual(h.parity_calls, 1)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], revision="rev-a", allow_version_change=True)))
        self.assertEqual(h.parity_calls, 2)                                      # allowed: checked again
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual((meta["revision_resolved"], meta["earlier"][-1]["revision_resolved"]), ("sha-2", "sha-1"))
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], revision="rev-b", allow_version_change=True)))
        self.assertEqual(h.parity_calls, 3)                                      # another revision: checked again
        rec = json.loads((out / "meta.json").read_text())["parity"]
        self.assertEqual((rec["revision"], rec["commit"]), ("rev-b", "sha-2"))


class StoryOnlyTest(TempDirTest):
    def toy_cfg(self, **over):
        from grs.config import load_config
        return load_config(str(REPO_ROOT / "configs/toy_crossed_story_only.yaml"), out_dir=str(self.tmp / "toy") + "/",
                           **over)

    def test_parity_inputs_from_story_cells(self):
        # toy_crossed has no own runs: the startup check uses its first 4 held-out story cells (no StopIteration).
        h = Harness(self, real_run_parity=True, hidden=4096)
        self.assertTrue(h.run(self.toy_cfg(stages=["extract"])))
        self.assertEqual(h.parity_calls, 1)
        got = h.parity_inputs[0]
        toy = load_dataset("toy_crossed")
        held = [t.id for t in toy.tasks() if t.split != "build"]
        cells = list(toy.cells(held[0]).items())[:4]
        engine = h.engines[0]
        want = [engine.tok.encode(engine.adapter.prompt_text(engine.tok, c.messages, toy.tools(), False)) for _, c in cells]
        self.assertEqual(got["prompts"], want)
        self.assertIs(got["fast"], engine)
        self.assertIs(got["ref"].setup_model, engine.model)                      # the reference shares the model
        self.assertTrue(got["ref"].detached)
        self.assertAlmostEqual(float(np.linalg.norm(got["d"])), 1.0, places=5)    # no directions yet: a random unit vector
        meta = json.loads((self.tmp / "toy" / "meta.json").read_text())
        self.assertIn(f"story cells {held[0]}/{cells[0][0]}", meta["parity"]["metrics"]["inputs"])

    def test_directions_on_the_toy_preset(self):
        # The toy contrasts are G, C, R, SC, SC_break: none takes a reserved name, so S stays the (absent) scale.
        h = Harness(self, hidden=4096)
        self.assertTrue(h.run(self.toy_cfg()))
        out = self.tmp / "toy"
        D = np.load(out / "directions.npz")
        self.assertEqual(D.files, ["d_G", "d_C", "d_R", "d_SC", "d_SC_break", "old", "colmatch", "rand", "S",
                                   "combined_norm"])
        self.assertTrue(np.isnan(D["S"]) and np.isnan(D["combined_norm"]))
        T = np.load(REPO_ROOT / "results/toy/goal4rl_dirs.npz")                 # Qwen3-8B, layer 24: v6b's controls
        np.testing.assert_array_equal(D["old"], unit(T["goalmet_L24"].astype(np.float32)))
        rep = json.loads((out / "directions_report.json").read_text())
        self.assertEqual(rep["controls"]["source"], "saved")
        self.assertEqual(set(rep["readouts"]), {"decision"})
        first = next(iter(rep["readouts"]["decision"]["d_SC"].values()))
        self.assertEqual(set(first), {"G", "C", "R", "SC", "SC_break"})
        self.assertEqual(np.load(out / "extract.npz")["acts"].shape[1:], (1, 3, 4096))


class TinyStoryDataset(Dataset):
    """A story-only dataset with n_cells cells in all (one held-out task, then build tasks; no own runs)."""

    name = "tiny_story"
    build_domains = ("x",)
    read_points = ("decision",)
    n_cells = 1

    def tasks(self):
        return [TaskMeta("h1", "x", "x_f1", "heldout_task"), TaskMeta("b1", "x", "x_f1", "build")]

    def cells(self, task_id):
        names = {"h1": ("AA",), "b1": ("AA", "AB", "BA")}[task_id]
        start = 0 if task_id == "h1" else 1
        return {c: Cell(story(task_id, c[0], c[1]), True, "W", None) for i, c in enumerate(names, start)
                if i < self.n_cells}

    def contrasts(self):
        return {}

    def set_hash(self):
        return f"tiny-story-{self.n_cells}"


class SmallStoryParityTest(TempDirTest):
    def run_with_cells(self, n):
        cls = type(f"TinyStory{n}", (TinyStoryDataset,), {"n_cells": n})
        h = Harness(self, real_run_parity=True)
        cfg = make_cfg(self.tmp / f"out{n}", dataset="tiny_story", stages=["extract"], read_points=["decision"])
        with mock.patch.dict(DATASETS, {"tiny_story": cls}):
            done = h.run(cfg)
        return h, done

    def test_one_and_two_cell_story_datasets(self):
        for n, want in ((1, ["h1/AA"]), (2, ["h1/AA", "b1/AA"])):
            with self.subTest(cells=n):
                h, done = self.run_with_cells(n)
                self.assertTrue(done)
                self.assertEqual(h.parity_calls, 1)
                self.assertEqual(len(h.parity_inputs[0]["prompts"]), n)       # every comparison runs on each prompt
                meta = json.loads((self.tmp / f"out{n}" / "meta.json").read_text())
                self.assertEqual(meta["parity"]["metrics"]["inputs"], "story cells " + ", ".join(want))

    def test_no_story_cell_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no own runs and no story cells"):
            self.run_with_cells(0)


class ParityCheckTest(unittest.TestCase):
    """grs.run.parity_check with the real engines on grs.engine.parity's tiny random Qwen3 (CPU)."""

    def engines(self):
        from grs.engine import get_engine
        from grs.engine.parity import DEFAULTS, tiny_setup
        model, facts, prompt, suffix = tiny_setup()
        common = dict(sampling=DEFAULTS.sampling, read_layers=DEFAULTS.read_layers, steer_layer=DEFAULTS.steer_layer,
                      gpu_frac=DEFAULTS.gpu_frac, ctx_cap=DEFAULTS.ctx_cap, **facts)
        ref, fast = get_engine("reference"), get_engine("fast")
        ref.setup(model, **common)
        fast.setup(model, **common)
        self.addCleanup(ref.detach)
        self.addCleanup(fast.detach)
        d = np.random.default_rng(3).normal(size=ref.hidden)
        return fast, ref, prompt, suffix, d / np.linalg.norm(d)

    def test_fast_matches_reference(self):
        fast, ref, prompt, suffix, d = self.engines()
        ok, m = grs_run.parity_check(fast, ref, [prompt], suffix, d, 1.5, turns=(24, 12))
        self.assertTrue(ok, m)
        self.assertEqual((m["runs"], m["positions"], m["prompts"]), (4, 4 * 36, 1))
        self.assertEqual({r["positions"] for r in m["rows"]}, {"turn1 before p0", "turn1 after p0", "turn2 (after tool)"})
        self.assertEqual({r["run"] for r in m["rows"]}, {"p0:none@prompt", "p0:none@turn1", "p0:d+4@prompt", "p0:d+4@turn1"})
        self.assertLess(m["lp"], 0.05)
        self.assertEqual((fast.force, fast.record, ref.force, ref.record), ({}, False, {}, False))

    def test_every_comparison_on_each_prompt(self):
        fast, ref, prompt, suffix, d = self.engines()
        for n in (2, 3):
            with self.subTest(prompts=n):
                prompts = [prompt[:40 + 5 * k] for k in range(n)]
                ok, m = grs_run.parity_check(fast, ref, prompts, suffix, d, 1.5, turns=(24, 12))
                self.assertTrue(ok, m)
                self.assertEqual((m["runs"], m["positions"], m["prompts"]), (4 * n, 4 * n * 36, n))
                self.assertEqual({r["run"] for r in m["rows"]},
                                 {f"p{k}:{c}@{w}" for k in range(n) for c in ("none", "d+4") for w in ("prompt", "turn1")})
                for k in range(n):
                    self.assertEqual({r["positions"] for r in m["rows"] if r["run"] == f"p{k}:d+4@turn1"},
                                     {"turn1 before p0", "turn1 after p0", "turn2 (after tool)"})
        with self.assertRaisesRegex(ValueError, "at least one prompt"):
            grs_run.parity_check(fast, ref, [], suffix, d, 1.5)

    def inject_reference_decode_oom(self, ref, min_rows, once=False):
        """The reference runs out of memory on a decode step of a batch with at least min_rows rows (every such step, or
        only the first one: a recoverable error)."""
        from grs.engine.hf_reference import OOM
        real, fired = ref._forward, []

        def forward(**kw):
            x = kw["input_ids"]
            if x.shape[1] == 1 and x.shape[0] >= min_rows and not (once and fired):
                fired.append(x.shape[0])
                raise OOM("CUDA out of memory (injected)")
            return real(**kw)
        ref._forward = forward
        return fired

    def test_reference_decode_oom_on_batches_cannot_upset_the_check(self):
        # Four prompts (a four-cell story dataset): every comparison is one run per engine call, so the reference never
        # batches rows, its out-of-memory retry never shrinks a batch under the recording callback, and the check ends.
        fast, ref, prompt, suffix, d = self.engines()
        fired = self.inject_reference_decode_oom(ref, min_rows=2, once=True)    # one recoverable OOM on a batch
        prompts = [prompt[:40 + 5 * k] for k in range(4)]
        ok, m = grs_run.parity_check(fast, ref, prompts, suffix, d, 1.5, turns=(24, 12))
        self.assertTrue(ok, m)
        self.assertEqual((m["runs"], m["positions"]), (16, 16 * 36))
        self.assertEqual(fired, [])                                    # no batch of two or more rows was ever decoded

    def test_reference_oom_with_one_run_says_parity_could_not_run(self):
        fast, ref, prompt, suffix, d = self.engines()
        fired = self.inject_reference_decode_oom(ref, min_rows=1)
        with self.assertRaisesRegex(RuntimeError, "startup parity could not run: the reference engine ran out of memory "
                                                  "with a single run"):
            grs_run.parity_check(fast, ref, [prompt], suffix, d, 1.5, turns=(24, 12))
        self.assertTrue(fired)

    def test_a_different_fast_engine_fails(self):
        fast, ref, prompt, suffix, d = self.engines()
        real = fast._forward

        def perturbed(**kw):                                   # a fast engine whose numbers drift
            out = real(**kw)
            out.last_hidden_state = out.last_hidden_state * 1.5
            return out
        fast._forward = perturbed
        ok, m = grs_run.parity_check(fast, ref, [prompt], suffix, d, 1.5, turns=(24, 12))
        self.assertFalse(ok)
        self.assertGreater(m["lp"], 0.05)


# ------------------------------------------------------------------ checkpoints and duplicate keys
class CheckpointTest(TempDirTest):
    def reference(self):
        ref = self.tmp / "ref"
        write_directions(ref)
        self.assertTrue(Harness(self).run(make_cfg(ref)))
        return ref

    def assert_resumes_to(self, out, ref):
        self.assertTrue(Harness(self).run(make_cfg(out)))
        for name, got in stage_rows(out).items():
            keys = [r["key"] for r in got]
            self.assertEqual(len(keys), len(set(keys)), name)
            self.assertEqual({r["key"]: r for r in got}, {r["key"]: r for r in stage_rows(ref)[name]}, name)

    def test_extend_failure_keeps_the_run(self):
        out = self.tmp / "out"
        write_directions(out)
        with self.assertRaisesRegex(RuntimeError, "extend failed"):
            Harness(self, fail_extend={("untouched|off|t1|r0", 0)}).run(make_cfg(out))
        saved = {s["key"]: s for s in json.loads((out / "untouched_off_active.json").read_text())}
        self.assertIn("untouched|off|t1|r0", saved)                     # its state before the failed turn
        self.assertEqual(saved["untouched|off|t1|r0"]["turns"], [])
        self.assert_resumes_to(out, self.reference())

    def test_append_failure_keeps_the_run(self):
        out = self.tmp / "out"
        write_directions(out)
        real, failed = grs.stages.append_jsonl, []

        def append(path, row):
            if str(path).endswith("untouched_off.jsonl") and not failed:
                failed.append(row["key"])
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(path, row)
        with mock.patch.object(grs.stages, "append_jsonl", append):
            with self.assertRaises(OSError):
                Harness(self).run(make_cfg(out))
        saved = {s["key"] for s in json.loads((out / "untouched_off_active.json").read_text())}
        self.assertIn(failed[0], saved)
        self.assertNotIn(failed[0], {r["key"] for r in read_jsonl(out / "untouched_off.jsonl")})
        self.assert_resumes_to(out, self.reference())

    def test_failed_submit_keeps_the_run(self):
        out = self.tmp / "out"
        write_directions(out)
        failed = []

        class FailingPool(ThreadPoolExecutor):
            def submit(self, fn, *args):
                if not failed:
                    failed.append(args[0].key)
                    raise RuntimeError("can't start new thread")
                return super().submit(fn, *args)
        with mock.patch.object(grs.stages, "ThreadPoolExecutor", FailingPool):
            with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                Harness(self).run(make_cfg(out))
        saved = {s["key"]: s for s in json.loads((out / "untouched_off_active.json").read_text())}
        self.assertIn(failed[0], saved)                                  # its state before that turn
        self.assertEqual(saved[failed[0]]["turns"], [])
        self.assert_resumes_to(out, self.reference())

    def test_interrupted_progress_write_then_two_resumes(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        prog = out / "untouched_off_progress.jsonl"
        stages = ["untouched_off", "steer_prompt_off"]
        short = make_cfg(out, stages=stages, run_hours=(300 + 1.5 + 3.5) / 3600)
        with mock.patch.object(grs.stages, "CKPT", 0.5):                # a progress row after every step
            self.assertFalse(h.run(short))
            self.assertTrue(prog.exists())
            with open(prog, "ab") as f:
                f.write(b'{"t": 99, "queu')                             # a progress write cut by the session end
            self.assertFalse(h.run(short))                              # resume 1
            with open(prog, "ab") as f:
                f.write(b"  \t")                                        # a whitespace-only fragment
            self.assertTrue(h.run(make_cfg(out, stages=stages)))        # resume 2
        data = prog.read_bytes()
        self.assertTrue(data.endswith(b"\n"))
        rows = grs.io.read_jsonl(prog, repair=False)
        self.assertNotIn(99, [r["t"] for r in rows])
        self.assertTrue(all({"t", "queued", "finished"} <= set(r) for r in rows))
        keys = [r["key"] for v in stage_rows(out).values() for r in v]
        self.assertEqual((len(keys), len(set(keys))), (10, 10))

    def test_workers_joined_before_the_workspace_goes(self):
        out = self.tmp / "out"
        write_directions(out)
        SLOW_WRITES.clear()

        def script(r):
            if r.key == "untouched|off|t1|r0" and not r.turns:
                return call("slow")
            return default_script(r)
        with self.assertRaisesRegex(RuntimeError, "engine failed"):
            Harness(self, script=script, fail_step=2).run(make_cfg(out, stages=["untouched_off"]))
        self.assertEqual(SLOW_WRITES, [True])          # its project folder still existed when the command ended

    def test_duplicate_planned_keys(self):
        out = self.tmp / "out"
        write_directions(out)
        cfg = make_cfg(out, stages=["untouched_off"])
        engine = FakeEngine(FakeClock())
        engine.load(cfg)
        with mock.patch.object(grs.sandbox, "run_cmd", fake_run_cmd), contextlib.redirect_stdout(io.StringIO()):
            st = grs.stages.Stages(cfg, TwoTaskDataset(), engine)
            try:
                ids = st.prompt_ids("t1", "off")
                runs = [grs.engine.new_run("prompt|off|t1|d+", "t1|prompt", "t1", "off", "prompt", "none", None, ids,
                                           len(ids) - 1, grs.stages.EMPTY, 20, 10 ** 9) for _ in range(2)]
                with self.assertRaisesRegex(ValueError, r"planned more than once.*prompt\|off\|t1\|d\+"):
                    st.run_stage("steer_prompt_off", runs)
                self.assertEqual(os.listdir(st.workdir), [])        # no project folder was made
            finally:
                st.close()
        self.assertEqual(engine.stepped, [])


# ------------------------------------------------------------------ JSONL files
class JsonlTest(TempDirTest):
    def test_unterminated_valid_last_line_gets_its_newline(self):
        path = self.tmp / "a.jsonl"
        path.write_text('{"k": 1}\n{"k": 2}')
        self.assertEqual(grs.io.read_jsonl(path), [{"k": 1}, {"k": 2}])
        self.assertEqual(path.read_text(), '{"k": 1}\n{"k": 2}\n')
        grs.io.append_jsonl(path, {"k": 3})
        self.assertEqual(grs.io.read_jsonl(path), [{"k": 1}, {"k": 2}, {"k": 3}])

    def test_half_written_last_line_is_dropped_with_a_warning(self):
        path = self.tmp / "a.jsonl"
        path.write_text('{"k": 1}\n{"k": 2}\n{"k": 3, "tur')
        with self.assertLogs("grs.io", "WARNING") as logs:
            self.assertEqual(grs.io.read_jsonl(path), [{"k": 1}, {"k": 2}])
        self.assertIn("half-written", logs.output[0])
        self.assertEqual(path.read_text(), '{"k": 1}\n{"k": 2}\n')

    def test_interior_corruption_raises(self):
        path = self.tmp / "a.jsonl"
        text = '{"k": 1}\n{"k": 2, bad\n{"k": 3}\n'
        path.write_text(text)
        with self.assertRaisesRegex(ValueError, f"{path.name}: line 2 is not valid JSON"):
            grs.io.read_jsonl(path)
        self.assertEqual(path.read_text(), text)                    # nothing dropped

    def test_valid_null_tail_is_kept(self):
        path = self.tmp / "a.jsonl"
        path.write_text('{"k": 1}\nnull')
        self.assertEqual(grs.io.read_jsonl(path), [{"k": 1}, None])
        self.assertEqual(path.read_text(), '{"k": 1}\nnull\n')

    def test_whitespace_only_tail_is_truncated(self):
        path = self.tmp / "a.jsonl"
        path.write_text('{"k": 1}\n   ')
        with self.assertLogs("grs.io", "WARNING"):
            self.assertEqual(grs.io.read_jsonl(path), [{"k": 1}])
        self.assertEqual(path.read_text(), '{"k": 1}\n')
        grs.io.append_jsonl(path, {"k": 2})
        self.assertEqual(grs.io.read_jsonl(path), [{"k": 1}, {"k": 2}])
        path.write_text('{"k": 1}\n \t')
        self.assertEqual(grs.io.read_jsonl(path, repair=False), [{"k": 1}])
        self.assertEqual(path.read_text(), '{"k": 1}\n \t')             # repair=False changes nothing

    def test_parse_jsonl_needs_complete_lines(self):
        self.assertEqual(grs.io.parse_jsonl(b'{"k": 1}\n\n{"k": 2}\n'), [{"k": 1}, {"k": 2}])
        with self.assertRaisesRegex(ValueError, "line 2 has no newline"):
            grs.io.parse_jsonl(b'{"k": 1}\n{"k": 2}', "x.jsonl")
        with self.assertRaisesRegex(ValueError, "line 1 is not valid JSON"):
            grs.io.parse_jsonl(b'{"k": \n', "x.jsonl")

    def test_read_without_repair(self):
        path = self.tmp / "a.jsonl"
        path.write_text('{"k": 1}\n{"k": 2}')
        self.assertEqual(grs.io.read_jsonl(path, repair=False), [{"k": 1}, {"k": 2}])
        self.assertEqual(path.read_text(), '{"k": 1}\n{"k": 2}')
        path.write_text('{"k": 1}\n{"k": ')
        with self.assertRaisesRegex(ValueError, "unterminated last line"):
            grs.io.read_jsonl(path, repair=False)
        self.assertEqual(path.read_text(), '{"k": 1}\n{"k": ')

    def test_append_needs_a_record_boundary(self):
        path = self.tmp / "a.jsonl"
        path.write_text('{"k": 1}')
        with self.assertRaisesRegex(ValueError, "unterminated"):
            grs.io.append_jsonl(path, {"k": 2})
        self.assertEqual(path.read_text(), '{"k": 1}')

    def test_real_sync_errors_are_raised(self):
        path = self.tmp / "a.jsonl"
        for code in (errno.EIO, errno.ENOSPC):
            with self.subTest(errno=code), mock.patch.object(grs.io.os, "fsync", side_effect=OSError(code, "fail")):
                with self.assertRaises(OSError) as ctx:
                    grs.io.append_jsonl(path, {"k": 1})
                self.assertEqual(ctx.exception.errno, code)
                with self.assertRaises(OSError):
                    grs.io.atomic_json(self.tmp / "b.json", {"k": 1})
        self.assertFalse((self.tmp / "b.json").exists())             # never replaced by an unsynced file

    def test_unsupported_fsync_is_skipped(self):
        with mock.patch.object(grs.io.os, "fsync", side_effect=OSError(errno.EINVAL, "not supported")):
            grs.io.append_jsonl(self.tmp / "a.jsonl", {"k": 1})
            grs.io.atomic_json(self.tmp / "b.json", {"k": 2})
        self.assertEqual(grs.io.read_jsonl(self.tmp / "a.jsonl"), [{"k": 1}])
        self.assertEqual(grs.io.read_json(self.tmp / "b.json"), {"k": 2})

    def test_write_errors_are_raised(self):
        with mock.patch("builtins.open", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            with self.assertRaises(OSError):
                grs.io.append_jsonl(self.tmp / "a.jsonl", {"k": 1})


# ------------------------------------------------------------------ project snapshots (grs/snapshot.py)
def tree(d):
    """{relative path: (bytes, executable)} of the regular files and {relative path: None} of the empty folders."""
    out = {}
    for root, dirs, files in os.walk(d):
        rel_root = os.path.relpath(root, d)
        if rel_root != "." and not dirs and not files:
            out[rel_root] = None
        for f in files:
            p = os.path.join(root, f)
            out[os.path.relpath(p, d)] = (Path(p).read_bytes(), bool(os.stat(p).st_mode & 0o111))
    return out


class SnapshotTest(TempDirTest):
    BASE = {"README.md": "hello\n", "src/a.py": "print(1)\n", "data": "x\n", "pkg/mod/b.txt": "b\n"}

    def project(self):
        d = self.tmp / "run"
        d.mkdir()
        snap_mod.restore(str(d), self.BASE)
        return d

    def roundtrip(self, d):
        snap = snap_mod.snapshot(str(d), self.BASE)
        again = self.tmp / "again"
        shutil.rmtree(again, ignore_errors=True)
        again.mkdir()
        snap_mod.restore(str(again), self.BASE, json.loads(json.dumps(snap)))   # as saved in a record
        self.assertEqual(tree(again), tree(d))
        return snap

    def test_roundtrip(self):
        d = self.project()
        (d / "README.md").write_text("changed\n")
        (d / "src" / "a.py").unlink()
        (d / "output" / "bin.dat").write_bytes(b"\x00\xff\x01")
        (d / "run.sh").write_text("#!/bin/sh\n")
        os.chmod(d / "run.sh", 0o755)
        (d / "empty" / "inner").mkdir(parents=True)
        snap = self.roundtrip(d)
        self.assertEqual(snap["deleted"], ["src/a.py"])
        self.assertEqual(snap["replaced"], [])
        self.assertEqual(snap["files"]["README.md"], "changed\n")
        self.assertFalse(snap["truncated"])

    def test_file_replaced_by_a_folder(self):
        d = self.project()
        (d / "data").unlink()
        (d / "data").mkdir()
        (d / "data" / "y.txt").write_text("y\n")
        snap = self.roundtrip(d)
        self.assertEqual(snap["replaced"], ["data"])

    def test_folder_replaced_by_a_file(self):
        d = self.project()
        shutil.rmtree(d / "pkg")
        (d / "pkg").write_text("now a file\n")
        snap = self.roundtrip(d)
        self.assertEqual(snap["replaced"], ["pkg"])
        self.assertIn("pkg/mod/b.txt", snap["deleted"])
        d2 = self.project_again("pkg2")
        shutil.rmtree(d2 / "pkg" / "mod")
        (d2 / "pkg" / "mod").write_text("inner folder now a file\n")
        self.assertEqual(snap_mod.snapshot(str(d2), self.BASE)["replaced"], ["pkg/mod"])

    def project_again(self, name):
        d = self.tmp / name
        d.mkdir()
        snap_mod.restore(str(d), self.BASE)
        return d

    def test_v6_snapshot_without_replaced(self):
        d = self.tmp / "run"
        d.mkdir()
        v6 = {"files": {"output/answer.txt": "42\n"}, "deleted": ["data"], "skipped": [], "truncated": False}
        snap_mod.restore(str(d), self.BASE, v6)
        self.assertEqual((d / "output" / "answer.txt").read_text(), "42\n")
        self.assertFalse((d / "data").exists())

    def test_unsafe_paths_raise_before_anything_is_written(self):
        outside = self.tmp / "victim.txt"
        outside.write_text("keep\n")
        bad_paths = ["../victim.txt", "/etc/hosts", "a/../../victim.txt", "", "a/..", "x\x00y", ".", "./", "./."]
        for bad in bad_paths:
            for snap in ({"files": {bad: "x"}, "deleted": []}, {"files": {}, "deleted": [bad]},
                         {"files": {}, "deleted": [], "replaced": [bad]}, {"files": {}, "deleted": [], "empty_dirs": [bad]}):
                with self.subTest(path=bad, snap=snap):
                    d = self.tmp / "run"
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir()
                    with self.assertRaises(ValueError):
                        snap_mod.restore(str(d), self.BASE, snap)
                    self.assertEqual(os.listdir(d), [])          # nothing written, base files included
            with self.subTest(base=bad), self.assertRaises(ValueError):
                snap_mod.restore(str(self.tmp / "run"), {bad: "x"})
        self.assertEqual(outside.read_text(), "keep\n")

    def test_backslash_and_dotted_names_roundtrip(self):
        # A backslash is an ordinary POSIX filename character: capture records it and restore accepts it.
        d = self.project()
        (d / "output" / "a\\b.txt").write_text("backslash\n")
        (d / "notes\\2026").mkdir()
        (d / "notes\\2026" / ".hidden").write_text("dot\n")
        snap = self.roundtrip(d)
        self.assertIn("output/a\\b.txt", snap["files"])
        self.assertFalse(snap["truncated"])
        for rel in list(snap["files"]) + snap["deleted"] + snap["replaced"] + snap["empty_dirs"]:
            self.assertEqual(snap_mod.check_rel(rel), rel)
        for ok in ("a//b", "./x", "a/./b", "a\\b", "..x", "x.."):
            self.assertEqual(snap_mod.check_rel(ok), ok)

    def test_output_folder_replaced_by_a_file(self):
        d = self.project()
        os.rmdir(d / "output")
        (d / "output").write_text("the model wrote a file named output\n")
        snap = self.roundtrip(d)
        self.assertEqual(snap["replaced"], ["output"])
        self.assertFalse(snap["truncated"])

    def test_output_folder_removed(self):
        d = self.project()
        os.rmdir(d / "output")
        snap = self.roundtrip(d)
        self.assertEqual(snap["replaced"], ["output"])

    def test_symlink_escape_raises(self):
        d, elsewhere = self.tmp / "run", self.tmp / "elsewhere"
        d.mkdir()
        elsewhere.mkdir()
        os.symlink(elsewhere, d / "link")
        with self.assertRaisesRegex(ValueError, "leaves the run folder"):
            snap_mod.inside(str(d), "link/x.txt")
        with self.assertRaisesRegex(ValueError, "leaves the run folder"):
            snap_mod.write_files(str(d), {"link/x.txt": "x"})
        self.assertEqual(os.listdir(elsewhere), [])
        self.assertEqual(snap_mod.inside(str(d), "ok/x.txt"), os.path.join(str(d), "ok/x.txt"))

    def test_symlinks_and_large_files_are_not_restorable(self):
        d = self.project()
        os.symlink("/etc/hosts", d / "link")
        snap = snap_mod.snapshot(str(d), self.BASE)
        self.assertEqual((snap["skipped"], snap["truncated"]), (["link"], True))
        d2 = self.project_again("big")
        (d2 / "big.bin").write_bytes(b"x" * (snap_mod.MAX_BYTES + 1))
        snap = snap_mod.snapshot(str(d2), self.BASE)
        self.assertTrue(snap["truncated"])
        self.assertNotIn("big.bin", snap["files"])

    def test_restored_modes_drop_special_bits(self):
        d = self.tmp / "run"
        d.mkdir()
        snap_mod.write_files(str(d), {"x.sh": {"b64": base64.b64encode(b"#!/bin/sh\n").decode(), "mode": 0o4755}})
        self.assertEqual(os.stat(d / "x.sh").st_mode & 0o7777, 0o755)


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

    def test_rand_seed_from_config(self):
        out = self.tmp / "out"
        self.assertTrue(Harness(self).run(make_cfg(out, stages=["extract", "directions"], rand_seed=7)))
        np.testing.assert_array_equal(np.load(out / "directions.npz")["rand"], random_directions(H, 20, 7))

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



# ------------------------------------------------------------------ decision log-odds, meta, ro paths
class ReadPointOrderTest(TempDirTest):
    def test_logodds_at_the_decision_token_in_any_order(self):
        outs = {}
        for name, points in (("dec_first", ["decision", "evidence"]), ("ev_first", ["evidence", "decision"])):
            h = Harness(self)
            self.assertTrue(h.run(make_cfg(self.tmp / name, stages=["extract"], read_points=points)))
            outs[name] = (np.load(self.tmp / name / "extract.npz"), h.engines[0])
        (a, eng_a), (b, eng_b) = outs["dec_first"], outs["ev_first"]
        np.testing.assert_array_equal(a["logodds"], b["logodds"])            # the decision token's, both times
        np.testing.assert_array_equal(a["acts"][:, ::-1], b["acts"])
        self.assertEqual(list(b["positions"]), ["evidence", "decision"])
        self.assertEqual(eng_a.logodds_at, eng_b.logodds_at)
        # the engine was asked for the decision token (listed second), not the first listed (evidence) token
        ds = TwoTaskDataset()
        st = grs.stages.Stages(make_cfg(self.tmp / "x"), ds, eng_b)
        self.addCleanup(st.close)
        items = st.story_items(ds, [(t.id, c, cell) for t in ds.tasks() for c, cell in ds.cells(t.id).items()],
                               ["evidence", "decision"])
        self.assertEqual(eng_b.logodds_at, [x["pos"][1] for x in items])
        self.assertTrue(all(x["pos"][0] < x["pos"][1] for x in items))
        _, lo_evidence = eng_b.forward_read([x["ids"] for x in items], [x["pos"] for x in items])   # first position
        self.assertFalse(np.array_equal(lo_evidence, b["logodds"]))


class MetaTest(TempDirTest):
    def test_meta_records_commit_and_layers(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"], sandbox_ro_paths=["/opt/conda"],
                                       sandbox_mode="fallback")))
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual((meta["revision_resolved"], meta["n_layers"], meta["steer_layer_resolved"]), (FAKE_SHA, 36, 24))
        self.assertEqual(h.ro_paths, ["/opt/conda"])                          # the sandbox gets sandbox_ro_paths
        self.assertEqual(h.sandbox_mode, "fallback")                           # and sandbox_mode

    def test_resume_refuses_another_commit(self):
        out = self.tmp / "out"
        write_directions(out)
        self.assertTrue(Harness(self).run(make_cfg(out, stages=["untouched_off"])))
        with self.assertRaisesRegex(RuntimeError, f"commit {FAKE_SHA}.*loaded commit {'a' * 40}"):
            Harness(self, commit="a" * 40).run(make_cfg(out, stages=["untouched_off"]))
        self.assertEqual(json.loads((out / "meta.json").read_text())["revision_resolved"], FAKE_SHA)
        self.assertFalse((out / ".writer_lease.json").exists())               # released after the refusal

    def test_sandbox_mode_none_skips_the_startup_check_for_story_stages(self):
        out = self.tmp / "out"
        h = Harness(self)
        self.assertTrue(h.run(make_cfg(out, stages=["extract", "directions"], sandbox_mode="none")))
        self.assertFalse(hasattr(h, "sandbox_mode"))                            # startup_check was never called
        self.assertIn("sandbox startup check skipped (sandbox_mode: none)", h.output)
        self.assertTrue((out / "extract.npz").exists() and (out / "directions.npz").exists())
        self.assertEqual(json.loads((out / "config.json").read_text())["sandbox_mode"], "none")

    def test_sandbox_mode_none_refuses_live_stages(self):
        with self.assertRaisesRegex(ValueError, r"sandbox_mode 'none'.*\['untouched_off'\].*need a sandbox"):
            make_cfg(self.tmp / "out", stages=["untouched_off"], sandbox_mode="none")
        cfg = make_cfg(self.tmp / "out2", stages=["extract"], sandbox_mode="none")   # a config edited after its checks
        cfg.stages.append("untouched_off")
        with self.assertRaisesRegex(RuntimeError, r"sandbox_mode 'none' with live stage\(s\) \['untouched_off'\]"):
            Harness(self).run(cfg)
        self.assertFalse((self.tmp / "out2" / ".writer_lease.json").exists())   # released after the refusal

    def test_story_only_run_sets_the_cuda_allocator_conf(self):
        """A story-only run sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before the model loads; a set value and
        live runs are left alone."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            h = Harness(self)
            self.assertTrue(h.run(make_cfg(self.tmp / "out", stages=["extract", "directions"], sandbox_mode="none")))
            self.assertEqual(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:True")
            self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", h.output)
        with mock.patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:64"}):
            self.assertTrue(Harness(self).run(make_cfg(self.tmp / "out2", stages=["extract"])))
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "max_split_size_mb:64")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            write_directions(self.tmp / "out3")
            h = Harness(self)
            self.assertTrue(h.run(make_cfg(self.tmp / "out3", stages=["untouched_off"])))
            self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", os.environ)
            self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", h.output)


# ------------------------------------------------------------------ writer lease
class LeaseTest(TempDirTest):
    def other_lease(self, out, age_s):
        out.mkdir(parents=True, exist_ok=True)
        lease = dict(session="other-session", host="other-host", pid=4242, started=time.time() - age_s - 5,
                     heartbeat=time.time() - age_s)
        (out / ".writer_lease.json").write_text(json.dumps(lease))
        return lease

    def test_live_lease_is_refused_before_any_output_is_read(self):
        out = self.tmp / "out"
        write_directions(out)
        lease = self.other_lease(out, age_s=60)
        h = Harness(self)
        with mock.patch.object(grs_run, "check_version", side_effect=AssertionError("meta.json read")):
            with self.assertRaisesRegex(RuntimeError, "another session.*other-host.*Stop the other runtime.*or wait"):
                h.run(make_cfg(out, stages=["untouched_off"]))
        self.assertEqual(h.engines, [])                                        # nothing loaded, nothing written
        self.assertEqual(json.loads((out / ".writer_lease.json").read_text()), lease)   # the other lease is kept
        self.assertFalse((out / "meta.json").exists())

    def test_stale_lease_is_taken_over_and_released(self):
        out = self.tmp / "out"
        write_directions(out)
        self.other_lease(out, age_s=16 * 60)
        h = Harness(self)
        seen = []
        real_refresh = grs.lease.WriterLease.refresh

        def refresh(lease, force=True):
            seen.append(json.loads(Path(lease.path).read_text()))
            return real_refresh(lease, force)
        with mock.patch.object(grs.lease.WriterLease, "refresh", refresh):
            self.assertTrue(h.run(make_cfg(out, stages=["untouched_off"])))
        self.assertIn("taking over a stale lease", h.output)
        self.assertEqual(seen[0]["took_over"]["session"], "other-session")
        self.assertEqual(seen[0]["session"], grs.lease.SESSION_ID)
        self.assertEqual({k for k in seen[0]}, {"session", "host", "pid", "started", "heartbeat", "took_over"})
        self.assertFalse((out / ".writer_lease.json").exists())               # released on a clean exit
        self.assertEqual(len(read_jsonl(out / "untouched_off.jsonl")), 4)

    def test_released_after_an_error_and_after_a_refusal(self):
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self, fail_step=1)
        with self.assertRaisesRegex(RuntimeError, "engine failed"):
            h.run(make_cfg(out, stages=["untouched_off"]))
        self.assertFalse((out / ".writer_lease.json").exists())
        self.assertTrue(Harness(self).run(make_cfg(out, stages=["untouched_off"])))   # the same process goes on

    def test_heartbeat_at_checkpoints(self):
        out = self.tmp / "out"
        write_directions(out)
        calls = []
        real_refresh = grs.lease.WriterLease.refresh

        def refresh(lease, force=True):
            calls.append(force)
            return real_refresh(lease, force)
        with mock.patch.object(grs.lease.WriterLease, "refresh", refresh), mock.patch.object(grs.stages, "CKPT", -1.0):
            self.assertTrue(Harness(self).run(make_cfg(out, stages=["untouched_off"])))
        self.assertIn(False, calls)                                            # the throttled loop renewal
        self.assertGreaterEqual(calls.count(True), 4)                          # phases, the stage start, checkpoints

    def test_lost_lease_stops_the_stage_without_writing(self):
        # another session takes the folder over mid-stage: the next renewal raises and nothing more is written
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        lease_path = out / ".writer_lease.json"

        rows_at_takeover = []

        class Takeover(FakeEngine):
            def step(self, runs, waiting=0):
                ended = super().step(runs, waiting)
                if self.n_step == 3:                    # during a step: its ended runs come back after the takeover
                    lease_path.write_text(json.dumps(dict(session="new-session", host="new-host", heartbeat=time.time())))
                    rows_at_takeover.append(len(read_jsonl(out / "untouched_off.jsonl")))
                return ended
        h.engine_cls = Takeover
        with mock.patch.object(grs.lease, "REFRESH_S", 0.0), mock.patch.object(grs.stages, "ThreadPoolExecutor",
                                                                                 SyncExecutor):
            with self.assertRaises(grs.lease.LeaseLost):
                h.run(make_cfg(out, stages=["untouched_off"]))
        self.assertEqual(len(read_jsonl(out / "untouched_off.jsonl")), rows_at_takeover[0])   # nothing appended after
        self.assertFalse((out / "untouched_off_active.json").exists())
        self.assertEqual(json.loads(lease_path.read_text())["session"], "new-session")   # not removed by release

    def test_displaced_writer_appends_nothing(self):
        # the default throttle (REFRESH_S 60 s of wall time, so the loop renewal does not run again in this test): the
        # forced check before every append stops a session whose lease was taken over during a step
        out = self.tmp / "out"
        write_directions(out)
        h = Harness(self)
        lease_path = out / ".writer_lease.json"
        rows_at_takeover = []

        class Takeover(FakeEngine):
            def step(self, runs, waiting=0):
                ended = super().step(runs, waiting)
                if self.n_step == 3:
                    lease_path.write_text(json.dumps(dict(session="new-session", host="new-host", heartbeat=time.time())))
                    rows_at_takeover.append(len(read_jsonl(out / "untouched_off.jsonl")))
                return ended
        h.engine_cls = Takeover
        self.assertEqual(grs.lease.REFRESH_S, 60.0)
        with mock.patch.object(grs.stages, "ThreadPoolExecutor", SyncExecutor):
            with self.assertRaises(grs.lease.LeaseLost):
                h.run(make_cfg(out, stages=["untouched_off"]))
        self.assertEqual(len(read_jsonl(out / "untouched_off.jsonl")), rows_at_takeover[0])   # nothing appended after
        self.assertFalse((out / "untouched_off_active.json").exists())
        self.assertEqual(json.loads(lease_path.read_text())["session"], "new-session")

    def test_stale_writer_checkpoint_refused_after_an_error(self):
        # the lease is taken over, then an unrelated error hits the old session: its error-path checkpoint save checks
        # the lease first, writes nothing and raises LeaseLost (chained to the error)
        out = self.tmp / "out"
        write_directions(out)
        lease_path = out / ".writer_lease.json"
        active = out / "untouched_off_active.json"
        before = []

        class TakeoverThenFail(FakeEngine):
            def step(self, runs, waiting=0):
                if self.n_step == 2:                     # a checkpoint exists by now (CKPT -1: one per loop)
                    before.append(active.read_bytes())
                    lease_path.write_text(json.dumps(dict(session="new-session", host="new-host", heartbeat=time.time())))
                    raise RuntimeError("engine failed after the takeover")
                return super().step(runs, waiting)
        h = Harness(self)
        h.engine_cls = TakeoverThenFail
        with mock.patch.object(grs.stages, "CKPT", -1.0), mock.patch.object(grs.stages, "ThreadPoolExecutor",
                                                                              SyncExecutor):
            with self.assertRaises(grs.lease.LeaseLost) as ctx:
                h.run(make_cfg(out, stages=["untouched_off"]))
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)
        self.assertIn("engine failed after the takeover", str(ctx.exception.__cause__))
        self.assertEqual(active.read_bytes(), before[0])                      # the checkpoint was not overwritten
        self.assertEqual(json.loads(lease_path.read_text())["session"], "new-session")

    def takeover_after(self, method, stages):
        """Run stages; right after Stages.<method> returns, another session takes the lease over. Returns the folder
        and the lease path; the run must raise LeaseLost."""
        out = self.tmp / "out"
        write_directions(out)
        lease_path = out / ".writer_lease.json"
        real = getattr(grs.stages.Stages, method)

        def wrapped(stages_self, *a, **kw):
            res = real(stages_self, *a, **kw)
            lease_path.write_text(json.dumps(dict(session="new-session", host="new-host", heartbeat=time.time())))
            return res
        with mock.patch.object(grs.stages.Stages, method, wrapped):
            with self.assertRaises(grs.lease.LeaseLost):
                Harness(self).run(make_cfg(out, stages=stages))
        self.assertEqual(json.loads(lease_path.read_text())["session"], "new-session")   # not removed by release
        return out

    def test_solvability_write_checks_the_lease(self):
        # the lease is taken over after the untouched runs: the solvability file is not written
        out = self.takeover_after("run_stage", ["untouched_off"])
        self.assertEqual(len(read_jsonl(out / "untouched_off.jsonl")), 4)                # the runs were appended
        self.assertFalse((out / "solvability_off.json").exists())
        self.assertFalse((out / "own_readouts_off.json").exists())

    def test_branch_state_write_checks_the_lease(self):
        # the lease is taken over just before the branch states are found: the states file is not written
        out = self.takeover_after("steer_task_ids", ["untouched_off", "steer_branch_off"])
        self.assertTrue((out / "solvability_off.json").exists())                        # written while it held the lease
        self.assertFalse((out / "states_off.json").exists())
        self.assertFalse((out / "steer_branch_off.jsonl").exists())

    def test_refresh_keeps_raising_after_a_loss(self):
        out = self.tmp / "unit"
        out.mkdir()
        with mock.patch.object(grs.lease, "sleep", lambda s: None):
            a = grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
        (out / ".writer_lease.json").write_text(json.dumps(dict(session="new-session", heartbeat=time.time())))
        for force in (True, False, True):
            with self.assertRaises(grs.lease.LeaseLost):
                a.refresh(force)
        a.release()                                                          # never removes the other session's lease
        self.assertEqual(json.loads((out / ".writer_lease.json").read_text())["session"], "new-session")

    def test_lease_unit(self):
        out = self.tmp / "unit"
        out.mkdir()
        self.enterContext(mock.patch.object(grs.lease, "sleep", lambda s: None))
        a = grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
        rec = json.loads((out / ".writer_lease.json").read_text())
        self.assertEqual(rec["session"], grs.lease.SESSION_ID)
        self.assertEqual(sorted(os.listdir(out)), [".writer_lease.json"])  # no temporary file left
        with mock.patch.object(grs.lease, "wall", lambda: rec["heartbeat"] + 30):
            a.refresh(force=False)                                             # throttled: under REFRESH_S
            self.assertEqual(json.loads((out / ".writer_lease.json").read_text())["heartbeat"], rec["heartbeat"])
        with mock.patch.object(grs.lease, "wall", lambda: rec["heartbeat"] + 90):
            a.refresh(force=False)
            self.assertEqual(json.loads((out / ".writer_lease.json").read_text())["heartbeat"], rec["heartbeat"] + 90)
        self.assertEqual(sorted(os.listdir(out)), [".writer_lease.json"])
        b = grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()     # the same process: its own lease
        b.release()
        self.assertFalse((out / ".writer_lease.json").exists())
        (out / ".writer_lease.json").write_text("{not json")                  # unreadable: stale
        logs = []
        grs.lease.WriterLease(str(out), log=logs.append).acquire().release()
        self.assertIn("unreadable", logs[0])
        (out / ".writer_lease.json").write_text(json.dumps(dict(session="someone-else", heartbeat=time.time() + 600)))
        with self.assertRaisesRegex(RuntimeError, "another session"):         # a heartbeat in the future is live
            grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()

    def test_acquire_waits_and_reads_back(self):
        # another session writes the lease during the read-back wait: acquire fails, and that lease stays
        out = self.tmp / "unit"
        out.mkdir()
        path = out / ".writer_lease.json"
        waits = []

        def sleep(s):
            waits.append(s)
            path.write_text(json.dumps(dict(session="racer", host="h2", heartbeat=time.time())))
        with mock.patch.object(grs.lease, "sleep", sleep):
            with self.assertRaisesRegex(RuntimeError, "at the same moment"):
                grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
        self.assertEqual(waits, [2.0])
        self.assertEqual(json.loads(path.read_text())["session"], "racer")
        self.assertEqual(sorted(os.listdir(out)), [".writer_lease.json"])

    def test_acquire_never_overwrites_a_lease_that_appears(self):
        # a live lease written between the first read and the link: the link fails, the other lease is kept
        out = self.tmp / "unit"
        out.mkdir()
        path = out / ".writer_lease.json"
        other = dict(session="racer", host="h2", pid=7, heartbeat=time.time())
        real_link = os.link

        def link(src, dst):
            path.write_text(json.dumps(other))
            return real_link(src, dst)
        with mock.patch.object(grs.lease, "sleep", lambda s: None), mock.patch("grs.lease.os.link", link):
            with self.assertRaisesRegex(RuntimeError, "being written by another session.*h2"):
                grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
        self.assertEqual(json.loads(path.read_text()), other)
        self.assertEqual(sorted(os.listdir(out)), [".writer_lease.json"])

    def test_acquire_without_hard_links(self):
        # Drive's FUSE mount may refuse os.link: the folder is checked again and the lease renamed into place
        out = self.tmp / "unit"
        out.mkdir()
        path = out / ".writer_lease.json"
        with mock.patch.object(grs.lease, "sleep", lambda s: None), \
                mock.patch("grs.lease.os.link", side_effect=PermissionError(1, "Operation not permitted")):
            a = grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
            self.assertEqual(json.loads(path.read_text())["session"], grs.lease.SESSION_ID)
            self.assertEqual(sorted(os.listdir(out)), [".writer_lease.json"])
            a.release()
            other = dict(session="racer", host="h2", heartbeat=time.time())
            real_read = grs.lease._read
            reads = []

            def read(p):                                 # the lease appears after the first read
                reads.append(p)
                if len(reads) == 2:
                    path.write_text(json.dumps(other))
                return real_read(p)
            with mock.patch.object(grs.lease, "_read", read), self.assertRaisesRegex(RuntimeError, "another session"):
                grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
        self.assertEqual(json.loads(path.read_text()), other)

    def test_takeover_only_of_the_lease_that_was_read(self):
        # the stale lease is renewed by its owner between the read and the replace: no takeover
        out = self.tmp / "unit"
        out.mkdir()
        path = out / ".writer_lease.json"
        stale = dict(session="old", host="h1", heartbeat=time.time() - 16 * 60)
        path.write_text(json.dumps(stale))
        fresh = dict(stale, heartbeat=time.time())
        real_write = grs.lease._write_tmp

        def write_tmp(p, session, obj):
            path.write_text(json.dumps(fresh))       # the old session renews while the new one prepares its lease
            return real_write(p, session, obj)
        with mock.patch.object(grs.lease, "sleep", lambda s: None), mock.patch.object(grs.lease, "_write_tmp", write_tmp):
            with self.assertRaisesRegex(RuntimeError, "being written by another session"):
                grs.lease.WriterLease(str(out), log=lambda *x: None).acquire()
        self.assertEqual(json.loads(path.read_text()), fresh)
        self.assertEqual(sorted(os.listdir(out)), [".writer_lease.json"])


# ------------------------------------------------------------------ replay: weights, steer layer, .gz sources
class ReplayIdentityTest(TempDirTest):
    def source(self, **engine_kw):
        src = self.tmp / "src"
        write_directions(src)
        self.assertTrue(Harness(self, **engine_kw).run(make_cfg(src, stages=["untouched_off"])))
        return src

    def replay(self, src, harness=None, **over):
        cfg = make_cfg(self.tmp / "out", stages=["steer_prompt_off"], source_dir=str(src) + "/", **over)
        return (harness or Harness(self)).run(cfg)

    def assert_nothing_published(self):
        for f in ("source.json", "untouched_off.jsonl", "directions.npz"):
            self.assertFalse((self.tmp / "out" / f).exists(), f)

    def test_refuses_another_commit(self):
        src = self.source(commit="a" * 40)
        with self.assertRaisesRegex(RuntimeError, f"commit {'a' * 40}.*loaded commit {FAKE_SHA}.*same weights"):
            self.replay(src)
        self.assert_nothing_published()

    def test_refuses_another_steer_layer(self):
        src = self.source()
        with self.assertRaisesRegex(RuntimeError, "layer 24.*steers at layer 18"):
            self.replay(src, read_layers=[0.5, 0.667, 0.833], steer_layer=0.5)
        self.assert_nothing_published()

    def test_refuses_a_source_without_commit_or_layer(self):
        src = self.source()
        meta = json.loads((src / "meta.json").read_text())
        for drop, pattern in (("revision_resolved", "cannot check that it holds the same weights"),
                              ("steer_layer_resolved", "built its directions at layer None")):
            with self.subTest(drop=drop):
                (src / "meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k != drop}))
                with self.assertRaisesRegex(RuntimeError, pattern):
                    self.replay(src)
                self.assert_nothing_published()

    def test_pinned_revision_stands_for_the_commit(self):
        src = self.source(commit=V6_REV)
        meta = json.loads((src / "meta.json").read_text())
        meta.pop("revision_resolved")
        meta["revision"] = V6_REV
        (src / "meta.json").write_text(json.dumps(meta))
        self.assertTrue(self.replay(src, Harness(self, commit=V6_REV)))

    def test_v6_runner_meta_needs_the_v6_commit(self):
        src = self.source()
        (src / "meta.json").write_text(json.dumps({"memo": {"runner": "abc"}, "set_sha": "two-task-set-1"}))
        with self.assertRaisesRegex(RuntimeError, f"commit {V6_REV}"):
            self.replay(src, Harness(self, commit="c" * 40), model="Qwen/Qwen3-8B")

    def gzip_source(self, src, names):
        for name in names:
            data = (src / name).read_bytes()
            (src / (name + ".gz")).write_bytes(gzip.compress(data))
            (src / name).unlink()

    def test_gz_source_files(self):
        src = self.source()
        plain = (src / "untouched_off.jsonl").read_bytes()
        self.gzip_source(src, ["untouched_off.jsonl", "solvability_off.json"])
        self.assertTrue(self.replay(src))
        out = self.tmp / "out"
        self.assertEqual((out / "untouched_off.jsonl").read_bytes(), plain)  # published plain, as the stages read it
        self.assertFalse((out / "untouched_off.jsonl.gz").exists())
        rec = json.loads((out / "source.json").read_text())
        self.assertEqual(rec["files"]["untouched_off.jsonl"], hashlib.sha256(plain).hexdigest())
        self.assertEqual(rec["source_files"], {"directions.npz": "directions.npz",
                                               "untouched_off.jsonl": "untouched_off.jsonl.gz",
                                               "solvability_off.json": "solvability_off.json.gz"})
        self.assertEqual(len(read_jsonl(out / "steer_prompt_off.jsonl")), 6)
        h2 = Harness(self)
        self.assertTrue(self.replay(src, h2))                                  # a rerun verifies the copy
        self.assertIn("matches source.json", h2.output)

    def test_gz_rows_are_checked(self):
        src = self.source()
        rows = read_jsonl(src / "untouched_off.jsonl")
        rows[0]["key"] = "untouched|off|t3|r0"
        (src / "untouched_off.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.gzip_source(src, ["untouched_off.jsonl"])
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            self.replay(src)
        self.assert_nothing_published()

    def test_plain_and_gz_must_agree_and_gz_must_be_valid(self):
        src = self.source()
        data = (src / "untouched_off.jsonl").read_bytes()
        (src / "untouched_off.jsonl.gz").write_bytes(gzip.compress(data))
        self.assertTrue(self.replay(src))                                      # the same bytes: fine
        shutil.rmtree(self.tmp / "out")
        (src / "untouched_off.jsonl.gz").write_bytes(gzip.compress(data + data[:10]))
        with self.assertRaisesRegex(RuntimeError, "differ: keep one"):
            self.replay(src)
        (src / "untouched_off.jsonl").unlink()
        (src / "untouched_off.jsonl.gz").write_bytes(b"not gzip")
        with self.assertRaisesRegex(RuntimeError, "not a valid gzip file"):
            self.replay(src)
        (src / "untouched_off.jsonl.gz").unlink()
        with self.assertRaisesRegex(RuntimeError, r"lacks untouched_off.jsonl \(or untouched_off.jsonl.gz\)"):
            self.replay(src)


class RepoArchiveReplayTest(TempDirTest):
    """The v6c preset replays the v6b archive shipped in the repo (results/realenv_v6b: untouched runs gzipped, meta.json
    written by the v6 runner)."""

    def test_v6c_replays_results_realenv_v6b(self):
        from grs.config import load_config
        cfg = load_config(str(REPO_ROOT / "configs/qwen3_8b_v6c_steer.yaml"), out_dir=str(self.tmp / "v6c2") + "/",
                          source_dir=str(REPO_ROOT / "results/realenv_v6b") + "/")
        os.makedirs(cfg.out_dir)
        ds = load_dataset("realenv_v6")
        held = [t.id for t in ds.tasks() if t.split != "build"]
        logs = []
        grs_run.prepare_replay(cfg, held, ds.set_hash(), "code-x", lambda *a: logs.append(" ".join(map(str, a))),
                               V6_REV, 24)
        out = Path(cfg.out_dir)
        rec = json.loads((out / "source.json").read_text())
        self.assertEqual(rec["source_files"]["untouched_off.jsonl"], "untouched_off.jsonl.gz")
        self.assertEqual(rec["source_files"]["untouched_on.jsonl"], "untouched_on.jsonl.gz")
        self.assertEqual((rec["model"], rec["revision_resolved"], rec["steer_layer"]), ("Qwen/Qwen3-8B", V6_REV, 24))
        for m in ("off", "on"):
            self.assertEqual((out / f"untouched_{m}.jsonl").read_bytes(),
                             gzip.decompress((REPO_ROOT / f"results/realenv_v6b/untouched_{m}.jsonl.gz").read_bytes()))
        st = grs.stages.Stages(cfg, ds, FakeEngine(FakeClock()))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                counts = {m: (len(st.prompt_runs(m)), len(st.branch_runs(m))) for m in ("off", "on")}
        finally:
            st.close()
        self.assertEqual(counts, {"off": (192, 160), "on": (96, 48)})


if __name__ == "__main__":
    unittest.main()
