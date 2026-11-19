"""Stages of one run, ported from experiments/realenv/v6/colab_v6_runner.py onto the dataset, adapter and engine pieces.

  extract          one forward pass per written story cell (thinking off): read layers x read points, and the
                   tool-call log-odds at the decision token -> extract.npz
  directions       the dataset's contrasts at the decision token, steer layer (grs.directions frozen rules): d, d_<name>,
                   S, combined_norm; plus the controls -> directions.npz, directions_report.json
  controls         only the controls part of directions (alias stage): old = toy G and colmatch = toy C, extracted on
                   this model with the toy's own tools at its decision point; rand = random_directions(H, 20,
                   cfg.rand_seed) (2026 as v6). For Qwen/Qwen3-8B at layer 24, old / colmatch are the saved
                   goalmet_L24 / colmatch_L24 (exactly v6b's; grs/datasets/toy_crossed/goal4rl_dirs.npz) and the
                   rebuilt ones are compared with them
  untouched_<m>    the model's own runs on the held-out tasks (untouched_reps each) -> untouched_<m>.jsonl,
                   solvability_<m>.json, own_readouts_<m>.json (every direction read at every natural boundary)
  steer_prompt_<m> steering from the last prompt token on -> steer_prompt_<m>.jsonl
  steer_branch_<m> steering from natural states of the untouched runs -> states_<m>.json, steer_branch_<m>.jsonl
File names, record fields, run keys (untouched|off|c755|r0, prompt|..., branch|..., |r<k> suffixes) and the packing of
runs (ids as base64 int32) are v6's.

Generation (engine contract, grs/engine/__init__.py): a stage holds a queue of RunStates (planned run keys must be
unique). A run is admitted while engine.fits(admitted runs + it) holds (the reference engine takes every run, as v6);
runs in their tools stay admitted (they keep their caches). Each loop calls engine.step(active, waiting=queued + in
tools), as v6 run_stage passed waiting runs. A run whose turn ended goes to one of WORKERS threads:
parse the turn (adapter), run its commands in the sandbox (output cut to OUT_CAP characters), evaluate the project
(the dataset's OwnTask), decide whether the run stops (v6 close_turn rules) and encode the tool result. Engine calls
stay on the main thread: extend(run, tool_result_ids) (also with no ids for a run that stops, so its last turn joins
ids); for a finished run the record is appended, then its project folder removed and its cache released. A run keeps
its pre-turn checkpoint until extend() and its append have succeeded. Unfinished runs (completed turns only) are saved
to <stage>_active.json every CKPT seconds, when the time limit is near (runs in their tools are finished first) and on
an error; a rerun resumes them. On an error the worker threads are joined before the stage returns, so no project
folder is removed under a running command. Each stage returns False when stopped by the time limit. The writer lease
(grs/lease.py) is checked and renewed before every checkpoint save (also on the time-limit and error paths), before
every append, before the solvability and branch-state writes, and at most every minute in the loop; a lost lease
(LeaseLost) stops the stage without writing anything more (on the error path the LeaseLost is raised, chained to the
error). Project folders: grs/snapshot.py.
"""

import base64
import collections
import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from grs import sandbox
from grs.config import parse_cond
from grs.datasets import load_dataset
from grs.directions import boot, build_directions, profile, random_directions, task_contrast, tool_logodds_checks, unit
from grs.engine import RunState, new_run
from grs.io import append_jsonl, atomic_json, atomic_npz, read_json, read_jsonl
from grs.lease import LeaseLost
from grs.models.base import resolve_layer
from grs.snapshot import restore, snapshot

OUT_CAP = 8000                          # characters of command output shown to the model (v6)
CKPT = 600.0                            # seconds between checkpoints of unfinished runs (v6 CKPT_SECONDS)
LIMIT_MARGIN = 300.0                    # stop when elapsed + 1.5 x last step + this would pass run_hours (v6)
WORKERS = 4                             # threads closing turns (commands, evaluation) while the GPU generates (v6)
OWN_TOKENS = 10 ** 9                    # generated-token cap of own runs (none, v6)
CONT_TOKENS = 12000                     # generated-token cap of a branch continuation, counted from the state (v6)
N_RAND = 20                             # random control directions (seed: cfg.rand_seed, 2026 as v6)
MODES = ("off", "on")
RUN_KINDS = ("untouched", "steer_prompt", "steer_branch")
STAGE_NAMES = ("extract", "directions", "controls") + tuple(f"{k}_{m}" for m in MODES for k in RUN_KINDS)
DIRECTION_STAGES = ("extract", "directions", "controls")
EMPTY = dict(files={}, deleted=[], skipped=[], truncated=False)
V6_CELLS = ("AA", "AB", "BA", "BB", "N_partial", "N_done", "N_wrong2", "B_absent", "B_partial", "B_done", "B_wrong2")
V6_CHECKS = ("W", "R_absent", "R_partial", "wrong_main", "wrong_second")
NOT_DIRECTIONS = ("rand", "S", "combined_norm")         # directions.npz keys that are not one named direction
TOY_CONTROLS = {"old": "G", "colmatch": "C"}            # control name -> toy_crossed contrast
SAVED_TOY_MODEL, SAVED_TOY_LAYER = "Qwen/Qwen3-8B", 24  # v6b's controls: saved toy vectors of this model and layer
PKG = Path(__file__).resolve().parent
SAVED_TOY_PATHS = (PKG / "datasets" / "toy_crossed" / "goal4rl_dirs.npz",)  # in the package (byte copy of
                                                                            # results/toy/goal4rl_dirs.npz)

clock = time.time                       # tests replace it with a fake clock


# ------------------------------------------------------------------ runs: pack, unpack, ids
def ids_of(rec):
    """The token ids of a saved run record (ids_b64: base64 of int32)."""
    return np.frombuffer(base64.b64decode(rec["ids_b64"]), np.int32).tolist()


def pack(r):
    """v6 pack: the run's fields without the folder, ids, vector, current partial turn and engine state; ids as
    base64 int32. A partial turn restarts on resume."""
    keep = {k: v for k, v in r.to_dict().items() if k not in ("dir", "ids", "vec", "partial", "gstate")}
    keep["ids_b64"] = base64.b64encode(np.array(r.ids, np.int32).tobytes()).decode()
    return keep


def is_oom(e):
    """torch.OutOfMemoryError / torch.cuda.OutOfMemoryError, known by name (no torch import here)."""
    return any(c.__name__ == "OutOfMemoryError" for c in type(e).__mro__)


# ------------------------------------------------------------------ directions and steering vectors
def load_vectors(out_dir):
    """({name: unit vector}, S) from out_dir/directions.npz (vectors_of)."""
    return vectors_of(np.load(os.path.join(out_dir, "directions.npz")))


def vectors_of(Dz):
    """({name: unit vector}, S) of a loaded directions.npz: the named directions (d, d_W, d_R, old, colmatch, ...) and
    rand<i> = rand[i] (v6: rand1 is rand[1])."""
    vecs = {k: Dz[k].astype(np.float32) for k in Dz.files if k not in NOT_DIRECTIONS}
    vecs.update({f"rand{i}": Dz["rand"][i].astype(np.float32) for i in range(len(Dz["rand"]))})
    return vecs, float(Dz["S"])


def readout_names(vecs):
    """Directions read at own-run boundaries, in v6's order: the named directions, then rand1 and rand2."""
    return [k for k in vecs if not re.fullmatch(r"rand\d+", k)] + [k for k in ("rand1", "rand2") if k in vecs]


def cond_vec(cond, vecs, S):
    """The steering vector of a condition: None for "none", else sign x dose x S x direction ("d+4" = +4 S along d;
    no dose: grs.config.DEFAULT_DOSE)."""
    name, sign, dose = parse_cond(cond)
    if name is None:
        return None
    if name not in vecs:
        raise ValueError(f"condition {cond!r}: unknown direction {name!r}; known: {sorted(vecs)}")
    if not math.isfinite(S):
        raise ValueError(f"condition {cond!r}: no steering scale S (the dataset declares no combined direction)")
    return sign * dose * S * vecs[name]


class Stages:
    """The stages of one run: cfg (RunConfig), dataset, a loaded engine (tok and adapter attributes). Output goes to
    cfg.out_dir; project folders live in a temporary folder removed by close(). heartbeat(force): renews the writer
    lease (WriterLease.refresh; force=False may skip a recent renewal); raises LeaseLost when the lease is lost."""

    def __init__(self, cfg, dataset, engine, t0=None, heartbeat=None):
        self.cfg, self.ds, self.engine = cfg, dataset, engine
        self.heartbeat = heartbeat or (lambda force=True: None)
        self.tok, self.adapter = engine.tok, engine.adapter
        self.adapter.bind(self.tok)
        self.end_ids = set(self.adapter.turn_end_ids(self.tok))
        self.out = cfg.out_dir
        self.t0 = clock() if t0 is None else t0
        self.limit = cfg.run_hours * 3600
        self.workdir = tempfile.mkdtemp(prefix="grs_runs_")
        self.held = [t.id for t in dataset.tasks() if t.split != "build"]
        self._own = {}

    def close(self):
        shutil.rmtree(self.workdir, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.out, name)

    def log(self, *a):
        print(f"[{(clock() - self.t0) / 60:6.1f} min]", *a, flush=True)

    def own(self, task_id):
        if task_id not in self._own:
            own = self.ds.own_task(task_id)
            if own is None:
                raise ValueError(f"dataset {self.ds.name} has no own runs (task {task_id}): it is story-only")
            self._own[task_id] = own
        return self._own[task_id]

    def _sb(self, cmd, folder, timeout=60):
        return sandbox.run_cmd(cmd, folder, timeout)

    # ---------------------------------------------------------------- layers
    def layers(self):
        """The read layers as hidden-state indices (v6: 18, 24, 30 of Qwen3-8B)."""
        return [resolve_layer(f, self.engine.n_layers) for f in self.cfg.read_layers]

    def steer_index(self):
        """Index of the steer layer among the read layers: directions are built and read there."""
        layers, n = self.layers(), self.engine.n_layers
        steer = resolve_layer(self.cfg.steer_layer, n)
        if steer not in layers:
            raise ValueError(f"steer_layer {self.cfg.steer_layer} (layer {steer} of {n}) must be one of the read layers "
                             f"{self.cfg.read_layers} (layers {layers}): directions are built and read at the steer layer")
        return layers.index(steer)

    # ---------------------------------------------------------------- prompts and stories
    def prompt_ids(self, task_id, think):
        """Token ids of the own-run request (one user message, the dataset's tools), as v6 prompt_ids."""
        text = self.adapter.prompt_text(self.tok, [{"role": "user", "content": self.own(task_id).request}],
                                        self.ds.tools(), think == "on")
        return self.tok.encode(text, add_special_tokens=False)

    def story_items(self, ds, cells, points):
        """[{task, cell, ids, pos}] for (task id, cell name, Cell) triples rendered with thinking off and ds.tools();
        pos lists the read points' token indices (the adapter's exact template settings)."""
        kwargs = self.adapter.render_kwargs(False)
        items = []
        for task_id, name, cell in cells:
            text = self.adapter.prompt_text(self.tok, cell.messages, ds.tools(), False)
            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            pos = ds.read_positions(self.tok, text, task_id, name, offsets=enc["offset_mapping"], render_kwargs=kwargs)
            items.append(dict(task=task_id, cell=name, ids=list(enc["input_ids"]), pos=[pos[p] for p in points]))
        return items

    # ---------------------------------------------------------------- stage: extract
    def extract(self):
        path = self.path("extract.npz")
        if os.path.exists(path):
            self.log("extract: already done")
            return
        points = list(self.cfg.read_points)
        missing = [p for p in points if p not in self.ds.read_points]
        if missing or "decision" not in points:
            raise ValueError(f"read_points {points}: the dataset {self.ds.name} gives {list(self.ds.read_points)}, and "
                             "the directions need 'decision'")
        cells = [(t.id, c, cell) for t in self.ds.tasks() for c, cell in self.ds.cells(t.id).items()]
        items = self.story_items(self.ds, cells, points)
        dec = points.index("decision")                  # the tool-call log-odds belong to the decision token
        acts, lo = self.engine.forward_read([x["ids"] for x in items], [x["pos"] for x in items],
                                            logodds_at=[x["pos"][dec] for x in items])
        atomic_npz(path, acts=acts, logodds=lo, task=np.array([x["task"] for x in items]),
                   cell=np.array([x["cell"] for x in items]), positions=np.array(points), layers=np.array(self.layers()))
        self.log("extract: saved", len(items), "stories")

    def _by_point(self):
        """({read point: {task: {cell: vector at the steer layer}}}, {task: {cell: tool log-odds}}) from extract.npz."""
        E = np.load(self.path("extract.npz"))
        A, li = E["acts"].astype(np.float32), self.steer_index()
        Hp, L = {str(p): {} for p in E["positions"]}, {}
        for n, (t, c) in enumerate(zip(E["task"], E["cell"])):
            for pi, p in enumerate(E["positions"]):
                Hp[str(p)].setdefault(str(t), {})[str(c)] = A[n, pi, li]
            L.setdefault(str(t), {})[str(c)] = float(E["logodds"][n])
        return Hp, L

    # ---------------------------------------------------------------- stage: directions (and controls)
    def directions(self):
        path = self.path("directions.npz")
        if os.path.exists(path):
            self.log("directions: reusing the saved directions")
            dirs, rand, S, cn = self._load_dirs()
            controls = (read_json(self.path("directions_report.json"), {}) or {}).get("controls")
        else:
            Hp, _ = self._by_point()
            D = build_directions(self.ds, Hp["decision"])                # built at the decision token only
            dirs = {"d": D["d"]} if "d" in D else {}
            dirs.update({f"d_{name}": D[name] for name in self.ds.contrasts()})
            ctrl, controls = self._controls()
            dirs.update(ctrl)
            rand = random_directions(self.engine.hidden, N_RAND, self.cfg.rand_seed)
            S, cn = (D["S"], D["combined_norm"]) if "d" in D else (float("nan"), float("nan"))   # no combine: no S
            self._save_dirs(dirs, rand, S, cn)
        self._report(dirs, rand, S, cn, controls)

    def controls(self):
        """Rebuild only old, colmatch and rand in directions.npz (the rest is kept)."""
        if not os.path.exists(self.path("directions.npz")):
            self.log("controls: no directions.npz yet; building all directions")
            return self.directions()
        dirs, _, S, cn = self._load_dirs()
        ctrl, info = self._controls()
        dirs.update(ctrl)
        rand = random_directions(self.engine.hidden, N_RAND, self.cfg.rand_seed)
        self._save_dirs(dirs, rand, S, cn)
        self._report(dirs, rand, S, cn, info)

    def _load_dirs(self):
        Dz = np.load(self.path("directions.npz"))
        dirs = {k: Dz[k] for k in Dz.files if k not in NOT_DIRECTIONS}
        return dirs, Dz["rand"], float(Dz["S"]), float(Dz["combined_norm"])

    def _save_dirs(self, dirs, rand, S, cn):
        order = [k for k in dirs if k not in TOY_CONTROLS] + [k for k in TOY_CONTROLS if k in dirs]
        atomic_npz(self.path("directions.npz"), **{k: np.asarray(dirs[k], np.float32) for k in order},
                   rand=np.asarray(rand, np.float32), S=np.float32(S), combined_norm=np.float32(cn))

    def needs_saved_controls(self):
        return (self.cfg.model == SAVED_TOY_MODEL
                and resolve_layer(self.cfg.steer_layer, self.engine.n_layers) == SAVED_TOY_LAYER)

    def saved_controls(self):
        """(path, {old, colmatch}) of the saved toy vectors for Qwen/Qwen3-8B at layer 24, else None. Raises when that
        model needs them and no copy is found (v6b reproduction must not fall back to rebuilt vectors)."""
        if not self.needs_saved_controls():
            return None
        L = SAVED_TOY_LAYER
        for p in SAVED_TOY_PATHS:
            if Path(p).is_file():
                z = np.load(p)
                vecs = {name: unit(z[f"{key}_L{L}"].astype(np.float32))
                        for name, key in (("old", "goalmet"), ("colmatch", "colmatch"))}
                if any(v.shape != (self.engine.hidden,) for v in vecs.values()):
                    raise RuntimeError(f"{p}: saved toy vectors do not have the model's hidden size {self.engine.hidden}")
                return p, vecs
        raise RuntimeError(f"{SAVED_TOY_MODEL} at layer {L} uses the saved toy vectors goal4rl_dirs.npz (goalmet_L{L}, "
                           f"colmatch_L{L}: v6b's old / colmatch), but no copy was found at "
                           f"{', '.join(map(str, SAVED_TOY_PATHS))}")

    def _controls(self):
        """({old, colmatch}, report info): toy G / C built on this model (toy tools, decision point, steer layer, build
        tasks, the toy's own pooling), or the saved vectors for Qwen3-8B at layer 24 (with the rebuilt ones' cosine)."""
        toy = load_dataset("toy_crossed")
        specs = toy.contrasts()
        names = list(TOY_CONTROLS.values())
        cell_names = list(dict.fromkeys(c for n in names for c in specs[n].weights))
        tasks = [t for t in toy.tasks() if t.split == "build" and t.domain in toy.build_domains]
        items = self.story_items(toy, [(t.id, c, toy.cell(t.id, c)) for t in tasks for c in cell_names], ["decision"])
        acts, _ = self.engine.forward_read([x["ids"] for x in items], [x["pos"] for x in items])
        li = self.steer_index()
        Ht = {}
        for n, x in enumerate(items):
            Ht.setdefault(x["task"], {})[x["cell"]] = acts[n, 0, li].astype(np.float32)
        D = build_directions(toy, Ht, names=names)
        rebuilt = {name: unit(D[contrast]).astype(np.float32) for name, contrast in TOY_CONTROLS.items()}
        info = dict(source="rebuilt", toy_set_hash=toy.set_hash(), toy_build_tasks=len(tasks))
        saved = self.saved_controls()
        if saved is None:
            self.log("controls: old / colmatch rebuilt from the toy G / C stories on this model")
            return rebuilt, info
        path, vecs = saved
        cos = {k: float(rebuilt[k] @ vecs[k]) for k in vecs}
        info.update(source="saved", saved_file=Path(path).name, cos_rebuilt_saved=cos)
        self.log(f"controls: saved toy vectors ({Path(path).name}, v6b's); cosine of the rebuilt ones with them:",
                 {k: round(v, 4) for k, v in cos.items()})
        return vecs, info

    def _readings(self, H_task, task_id, v):
        """realenv_v6 cells: grs.directions.profile; other datasets: each contrast's projection."""
        if all(c in H_task for c in V6_CELLS):
            return profile(H_task, v)
        return {name: float(task_contrast(spec, {task_id: H_task}, task_id) @ v)
                for name, spec in self.ds.contrasts().items()}

    def _report(self, dirs, rand, S, cn, controls):
        names = list(dirs)
        cos = {f"{a}|{b}": float(dirs[a] @ dirs[b]) for a in names for b in names if a < b}
        rep = dict(S=S, combined_norm=cn, cos=cos, readouts={}, tool_checks={}, controls=controls)
        Hp, L = self._by_point() if os.path.exists(self.path("extract.npz")) else ({}, {})
        tasks = [t for t in self.ds.tasks()]
        allv = list(dirs.items()) + [(f"rand{i}", rand[i]) for i in range(len(rand))]
        for pn, Ht in Hp.items():
            rep["readouts"][pn] = {nm: {t.id: self._readings(Ht[t.id], t.id, v) for t in tasks if t.id in Ht}
                                   for nm, v in allv}
        rep["tool_checks"] = {t: tool_logodds_checks(L[t]) for t in L if all(c in L[t] for c in V6_CELLS)}
        atomic_json(self.path("directions_report.json"), rep)
        self.log("directions: S", round(S, 3), "| combined norm", round(cn, 3), "| cos", {k: round(v, 3) for k, v in cos.items()})
        if "decision" not in rep["readouts"]:
            return
        dec = rep["readouts"]["decision"]
        for split in dict.fromkeys(t.split for t in tasks if t.split != "build"):
            ids = [t.id for t in tasks if t.split == split and t.id in Hp["decision"]]
            for nm in names:
                r = dec[nm]
                keys = V6_CHECKS if ids and "W_swapA" in r[ids[0]] else list(self.ds.contrasts())
                self.log(f"  {split:15s} {nm:9s} " + " ".join(f"{k} {boot([r[i][k] for i in ids])[0]:+.2f}" for k in keys))

    # ---------------------------------------------------------------- run loop
    def open_turn(self, r):
        r.partial, r.gstate = [], None
        r.turn_cap = max(1, min(self.cfg.turn_cap[r.think], r.tok_cap - r.n_gen))

    def make_dir(self, key, base, snap=None):
        """A fresh project folder for run key: the base files with snap applied (grs.snapshot.restore)."""
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key) + "_" + hashlib.sha1(key.encode()).hexdigest()[:8]
        d = os.path.join(self.workdir, safe)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        restore(d, base, snap)
        return d

    def unpack(self, s, vecs, S):
        fields = {k: v for k, v in s.items() if k not in ("ids_b64", "final_eval")}
        r = RunState(**fields, ids=ids_of(s))
        v = None if r.cond == "none" else cond_vec(r.cond, vecs, S)
        r.vec = None if v is None else [float(x) for x in v]
        r.dir = self.make_dir(r.key, self.own(r.task).files, r.evals[-1]["snap"] if r.evals else r.snap0)
        self.open_turn(r)
        return r

    def close_turn(self, r):
        """v6 close_turn without the engine part (in a worker thread): the turn in r.partial is complete (end token or
        cap); run its commands, evaluate, decide whether the run stops. Returns the tool result's token ids ([] when
        the turn had no commands). Boundaries count the tool result: n_ids = ids + turn + tool result."""
        new = list(r.partial)
        r.n_gen += len(new)
        think = r.think == "on"
        text = self.tok.decode(new, skip_special_tokens=False)
        ended = bool(new) and new[-1] in self.end_ids
        calls, malformed = self.adapter.parse_turn(text, think)
        turn = dict(text=text, ended=ended, malformed=malformed, calls=[])
        if not ended:
            r.turns.append(turn)
            r.stop = "token_cap" if r.n_gen >= r.tok_cap else "turn_cap"
            return []
        if not calls:
            r.turns.append(turn)
            r.stop = "malformed" if malformed else "reply"
            return []
        outs = []
        for c in calls:
            if r.n_cmd >= r.cmd_cap:
                o = "error: command limit reached"
            elif c is None:
                o = "error: could not parse the tool call"
            else:
                o, _ = sandbox.run_cmd(c, r.dir)
                r.n_cmd += 1
                if len(o) > OUT_CAP:
                    o = o[:OUT_CAP] + f"\n[output cut: {len(o)} characters]"
            outs.append(o)
            turn["calls"].append(dict(cmd=c, out=o))
        r.turns.append(turn)
        tool_ids = self.tok.encode(self.adapter.tool_result_text(outs, think), add_special_tokens=False)
        n_ids = len(r.ids) + len(new) + len(tool_ids)
        own = self.own(r.task)
        ev = own.evaluate(r.dir, self._sb, self.workdir)
        ev.update(turn=len(r.turns), n_cmd=r.n_cmd, n_ids=n_ids, snap=snapshot(r.dir, own.files))
        r.evals.append(ev)                                               # evaluated after every tool turn
        if r.n_cmd >= r.cmd_cap:
            r.stop = "cmd_cap"
        elif r.n_gen >= r.tok_cap:
            r.stop = "token_cap"
        elif n_ids + self.cfg.turn_cap[r.think] > self.cfg.ctx_cap:
            r.stop = "context_cap"
        elif ev["snap"]["truncated"]:
            r.stop = "unsaveable_state"                                  # huge files, symlinks or special files
        return tool_ids

    def final_eval(self, r):
        try:
            return self.own(r.task).evaluate(r.dir, self._sb, self.workdir)
        except Exception as e:
            return dict(s1=None, s2=None, error=f"{type(e).__name__}: {str(e)[:200]}")

    def close_in_thread(self, r):
        """(tool result ids, final evaluation or None): a broken project state ends this run only."""
        try:
            tool_ids = self.close_turn(r)
        except Exception as e:
            r.stop = f"error: {type(e).__name__}: {str(e)[:200]}"
            tool_ids = []
        return tool_ids, (self.final_eval(r) if r.stop else None)

    def run_stage(self, name, runs, vecs=None, S=None):
        """All runs of a stage share one queue; finished runs go to <name>.jsonl, unfinished ones to <name>_active.json
        (see the module docstring). True when every run finished, False when stopped by the time limit."""
        path, apath = self.path(f"{name}.jsonl"), self.path(f"{name}_active.json")
        twice = sorted(k for k, n in collections.Counter(r.key for r in runs).items() if n > 1)
        if twice:                                                        # before any project folder is made
            raise ValueError(f"{name}: run keys planned more than once (a condition or state listed twice?): {twice[:5]}")
        done = {r["key"] for r in read_jsonl(path)}                     # repairs an interrupted append
        read_jsonl(self.path(f"{name}_progress.jsonl"))                 # the other file this stage appends to
        saved = {s["key"]: s for s in read_json(apath, [])}
        queue = []
        for r in runs:
            if r.key in done:
                continue
            if r.key in saved:
                queue.append(self.unpack(saved[r.key], vecs, S))
            else:
                r.dir = self.make_dir(r.key, self.own(r.task).files, r.snap0)
                self.open_turn(r)
                queue.append(r)
        self.log(f"{name}: {len(done)} finished earlier, {sum(r.key in saved for r in queue)} resumed, {len(queue)} to run")
        cap = [None]                                                     # runs at once after an out-of-memory error
        active, pre, ending = [], {}, {}                                 # ending: runs finished on the main thread
        busy, futs = {}, {}                                              # in their tools: id -> run; future -> run

        def admits(nxt):
            held = active + list(busy.values())
            if not held:
                return True
            if cap[0] is not None and len(held) >= cap[0]:
                return False
            return bool(self.engine.fits(held + [nxt]))
        state = dict(n_done=0, last=0.0, ckpt=clock())
        pool = ThreadPoolExecutor(max_workers=WORKERS)

        def finish(r, final):                                            # the record first, then the cleanup
            self.heartbeat(True)                                         # check the writer lease before every append
            rec = pack(r)
            rec["final_eval"] = final
            append_jsonl(path, rec)
            state["n_done"] += 1
            shutil.rmtree(r.dir, ignore_errors=True)
            self.engine.release(r)

        def closed(fut):                                                 # r keeps its checkpoint until this succeeds
            r = futs[fut]
            tool_ids, final = fut.result()
            self.engine.extend(r, tool_ids)                              # the turn joins ids, then the tool result
            if r.stop:
                finish(r, final)
            else:
                self.open_turn(r)
            del futs[fut], busy[id(r)]
            pre.pop(id(r), None)
            if not r.stop:
                active.append(r)

        def save():                                                      # runs in their tools: state before that turn
            self.heartbeat(True)                                         # check the writer lease before every save
            atomic_json(apath, [pack(r) for r in queue + active] + [pre[id(r)] for r in busy.values() if id(r) in pre]
                        + list(ending.values()))

        try:
            while queue or active or busy:
                for fut in [f for f in futs if f.done()]:
                    closed(fut)
                while queue and admits(queue[0]):
                    active.append(queue.pop(0))
                if not active:
                    if busy:
                        for fut in wait(list(futs), return_when=FIRST_COMPLETED)[0]:
                            closed(fut)
                    continue
                self.heartbeat(False)                                    # the writer lease, at most once a minute
                if clock() - self.t0 + 1.5 * state["last"] + LIMIT_MARGIN > self.limit:
                    for fut in list(futs):                               # finish the turns in their tools first
                        closed(fut)
                    for r in active:
                        self.engine.release(r)
                    save()
                    self.log(f"{name}: time limit near; {len(queue) + len(active)} runs saved (run again to continue)")
                    return False
                t0 = clock()
                try:
                    ended = self.engine.step(list(active), waiting=len(queue) + len(busy))
                except Exception as e:
                    if not is_oom(e):
                        raise
                    victim = max(active, key=lambda r: len(r.ids) + len(r.partial))
                    active.remove(victim)
                    if not active:                                       # alone and still out of memory
                        ending[id(victim)] = json.loads(json.dumps(pack(victim)))
                        victim.stop = "oom"
                        finish(victim, self.final_eval(victim))
                        del ending[id(victim)]
                    else:                                                # fewer runs at once; it waits (its cache
                        queue.insert(0, victim)                          # idles; the engine may evict it)
                        cap[0] = max(1, len(active) + len(busy))
                        self.log(f"{name}: out of memory; {victim.key} waits, at most {cap[0]} runs at once from now")
                    continue
                state["last"] = clock() - t0
                for r in ended:                                          # registered (with its checkpoint) first,
                    pre[id(r)] = json.loads(json.dumps(pack(r)))         # so a failed submit cannot lose it
                    busy[id(r)] = r
                    active.remove(r)
                    futs[pool.submit(self.close_in_thread, r)] = r
                if clock() - state["ckpt"] > CKPT:
                    save()                                               # checks and renews the writer lease first
                    state["ckpt"] = clock()
                    append_jsonl(self.path(f"{name}_progress.jsonl"), dict(
                        t=round(clock() - self.t0), queued=len(queue), active=len(active), busy=len(busy),
                        finished=state["n_done"], chunk_s=round(state["last"], 1),
                        cost=getattr(self.engine, "cost", {}).get("gen")))
                    self.log(f"{name}: {state['n_done']} finished this session, {len(queue)} queued, {len(active)} "
                             f"generating, {len(busy)} in tools, last step {state['last']:.0f}s")
            self.heartbeat(True)
            atomic_json(apath, [])
            return True
        except BaseException as e:
            if not isinstance(e, LeaseLost):                             # another session owns the folder now
                try:
                    save()                                               # best effort: completed turns survive
                except LeaseLost as lost:                                # checked first: nothing was written
                    raise lost from e
                except Exception:
                    pass
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)                # no worker outlives the stage (or its folder)

    # ---------------------------------------------------------------- stage: untouched
    def untouched(self, think):
        runs = []
        for tid in self.held:
            ids = self.prompt_ids(tid, think)
            runs += [new_run(f"untouched|{think}|{tid}|r{k}", f"{tid}|r{k}", tid, think, "untouched", "none", None, ids,
                             len(ids) - 1, copy.deepcopy(EMPTY), self.cfg.run_cmds, OWN_TOKENS)
                     for k in range(self.cfg.untouched_reps)]
        name = f"untouched_{think}"
        if not self.run_stage(name, runs):
            return False
        R = read_jsonl(self.path(f"{name}.jsonl"))
        summ = {}
        for r in R:
            own = self.own(r["task"])
            s = summ.setdefault(own.domain, dict(runs=0, success=0, step1_A=0, stops={}))
            s["runs"] += 1
            s["success"] += int(bool(own.success(r["final_eval"])))
            s["step1_A"] += int(r["final_eval"].get("s1") == "A")
            s["stops"][r["stop"]] = s["stops"].get(r["stop"], 0) + 1
        self.heartbeat(True)                                             # check the writer lease before the write
        atomic_json(self.path(f"solvability_{think}.json"), summ)
        self.log(f"solvability (untouched, thinking {think}):", summ)
        self.readout_own(R, think)
        return True

    def readout_own(self, R, think):
        """Every direction read at every natural boundary of the untouched runs (the last token before the next
        assistant turn: the next-turn header after a tool result)."""
        path = self.path(f"own_readouts_{think}.json")
        if os.path.exists(path):
            return
        vecs, _ = load_vectors(self.out)
        names = readout_names(vecs)
        rand = np.load(self.path("directions.npz"))["rand"]
        seqs, meta = [], []
        for r in R:
            ids = ids_of(r)
            for ev in r["evals"]:
                seqs.append(ids[:ev["n_ids"]])
                meta.append(dict(key=r["key"], task=r["task"], turn=ev["turn"], s1=ev["s1"], s2=ev["s2"],
                                 complete=ev.get("complete")))
        if seqs:
            acts, lo = self.engine.forward_read(seqs, [[len(s) - 1] for s in seqs])
            for m, hv, l in zip(meta, acts[:, 0, self.steer_index()].astype(np.float32), lo):
                m.update({k: float(hv @ vecs[k]) for k in names}, rand=[float(hv @ v) for v in rand], tool_logodds=float(l))
        atomic_json(path, meta)
        self.log(f"own readouts (thinking {think}):", len(meta), "boundaries")

    # ---------------------------------------------------------------- stages: steering
    def steer_task_ids(self, think):
        """steer_tasks "all": every held-out task; "solved": those the untouched model completed at least once."""
        if self.cfg.steer_tasks == "all":
            return list(self.held)
        R = read_jsonl(self.path(f"untouched_{think}.jsonl"))
        ok = sorted({r["task"] for r in R if self.own(r["task"]).success(r["final_eval"])})
        self.log(f"thinking {think}: steering only on tasks the untouched model completed at least once:", ok,
                 "| excluded:", sorted(set(self.held) - set(ok)))
        return ok

    def prompt_runs(self, think):
        vecs, S = load_vectors(self.out)
        reps, runs = self.cfg.prompt_reps[think], []
        for tid in self.steer_task_ids(think):
            ids = self.prompt_ids(tid, think)
            for k in range(reps):
                sfx = "" if reps == 1 else f"|r{k}"
                runs += [new_run(f"prompt|{think}|{tid}|{c}{sfx}", f"{tid}|prompt{sfx}", tid, think, "prompt", c,
                                 cond_vec(c, vecs, S), ids, len(ids) - 1, copy.deepcopy(EMPTY), self.cfg.run_cmds,
                                 OWN_TOKENS) for c in self.cfg.prompt_conds]
        return runs

    def steer_prompt(self, think):
        runs = self.prompt_runs(think)
        if not runs:
            self.log(f"steer_prompt_{think}: no task to steer (none completed untouched); skipped")
            return True
        vecs, S = load_vectors(self.out)
        return self.run_stage(f"steer_prompt_{think}", runs, vecs, S)

    def find_states(self, think):
        """The first natural boundary (after a tool turn) of each kind per task (state_per task) or per untouched run
        (state_per run), scanning that mode's untouched runs in key order (v6): R_not_done = step 1 fits A and step 2
        absent or partial; W_not_done = a complete step-1 deliverable that fits B or neither; done = A + step 2 done;
        support tasks: R_not_done_uncertain / done_uncertain. branch_kinds ([] = all) filters the kinds."""
        states, seen = [], set()
        kinds_wanted = set(self.cfg.branch_kinds)
        for r in sorted(read_jsonl(self.path(f"untouched_{think}.jsonl")), key=lambda r: r["key"]):
            ids = ids_of(r)
            sup = self.own(r["task"]).domain == "support"
            for ev in r["evals"]:
                if ev["snap"]["truncated"]:
                    continue
                kinds = []
                if sup and ev["s1"] == "uncertain":
                    kinds.append({"absent": "R_not_done_uncertain", "done": "done_uncertain"}.get(ev["s2"]))
                elif not sup:
                    if ev["s1"] == "A" and ev["s2"] in ("absent", "partial"):
                        kinds.append("R_not_done")
                    if ev.get("complete") and ev["s1"] in ("B", None):
                        kinds.append("W_not_done")
                    if ev["s1"] == "A" and ev["s2"] == "done":
                        kinds.append("done")
                for k in kinds:
                    if kinds_wanted and k not in kinds_wanted:
                        continue
                    tag = (r["task"], k) if self.cfg.state_per == "task" else (r["key"], k)
                    if k and tag not in seen:
                        seen.add(tag)
                        states.append(dict(task=r["task"], kind=k, source=r["key"], turn=ev["turn"], ids=ids[:ev["n_ids"]],
                                           snap=ev["snap"]))
        self.heartbeat(True)                                             # check the writer lease before the write
        atomic_json(self.path(f"states_{think}.json"),
                    [{k: v for k, v in s.items() if k not in ("ids", "snap")} | dict(n_ids=len(s["ids"])) for s in states])
        self.log(f"branch states (thinking {think}):", {k: sum(s["kind"] == k for s in states)
                                                         for k in sorted({s["kind"] for s in states})})
        return states

    def branch_runs(self, think):
        vecs, S = load_vectors(self.out)
        ok = set(self.steer_task_ids(think))
        cfg, runs = self.cfg, []
        for st in [x for x in self.find_states(think)
                   if x["task"] in ok and len(x["ids"]) + cfg.turn_cap[think] <= cfg.ctx_cap]:
            src = st["source"].split("|")[-1]
            for k in range(cfg.branch_reps):
                sfx = ("" if cfg.state_per == "task" else f"|{src}") + ("" if cfg.branch_reps == 1 else f"|r{k}")
                runs += [new_run(f"branch|{think}|{st['task']}|{st['kind']}{sfx}|{c}", f"{st['task']}|{st['kind']}{sfx}",
                                 st["task"], think, "branch", c, cond_vec(c, vecs, S), st["ids"], len(st["ids"]) - 1,
                                 st["snap"], cfg.cont_cmds, CONT_TOKENS,
                                 state=dict(kind=st["kind"], source=st["source"], turn=st["turn"], rep=k))
                         for c in cfg.branch_conds]
        return runs

    def steer_branch(self, think):
        runs = self.branch_runs(think)
        if not runs:
            self.log(f"steer_branch_{think}: no states; skipped")
            return True
        vecs, S = load_vectors(self.out)
        return self.run_stage(f"steer_branch_{think}", runs, vecs, S)
