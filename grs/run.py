"""Driver: run every stage of a run config in order, resumable from its output folder (e.g. on Google Drive).

    python -m grs.run --config configs/X.yaml [--model M] [--dataset D] [--allow-version-change]

The notebook calls run(cfg, code_hash=CODE_HASH). Order of work:
  1. checks that need no model: stage names; the version guard (an out_dir whose meta.json has another config_hash,
     code_hash or set_hash is refused unless allow_version_change); replay (source_dir): the source is checked (same
     model and set_hash, another code_hash is fine; the untouched runs are exactly the planned keys), then its
     directions and untouched runs are published into out_dir with source.json (prepare_replay)
  2. the sandbox check (grs.sandbox.startup_check), then the model through the engine named by cfg.engine; with the
     fast engine, the startup parity check against the reference engine on the same model (run_parity; skipped when
     meta.json records a pass for this code_hash, model id, revision and resolved commit, or with skip_parity); a fail
     raises before any stage
  3. config.json (dataclasses.asdict of the config), meta.json (config_hash, code_hash, set_hash, model, revision,
     parity: {passed, metrics, code_hash, model, revision, commit}) and
     versions.json (torch, transformers, GPU of every session)
  4. cfg.stages in order (grs/stages.py); False as soon as one stops at run_hours (run again to continue)
Replay skips extract, directions, controls and untouched: the steering cohort is new (this engine's random draws differ
from the source run's, so the source's own steering runs are neither continued nor mixed in).
A meta.json written by the v6 runner (memo, set_sha) is read as model Qwen/Qwen3-8B with set_hash = set_sha.
"""

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np

from grs import engine as engines
from grs import sandbox
from grs import stages as stage_mod
from grs.config import config_hash, load_config
from grs.datasets import load_dataset
from grs.io import atomic_json, fsync, parse_jsonl, read_json

GUARDED = ("config_hash", "code_hash", "set_hash")      # a change in any of these means another version
V6_RUNNER_MODEL = "Qwen/Qwen3-8B"                         # the only model the v6 runner ran
REPLAY_SKIPS = ("extract", "directions", "controls", "untouched")


def code_hash_of_sources():
    """sha256 of the grs package as a deterministic tar (the notebook's CODE_HASH for the same sources)."""
    from grs.notebook_cells import code_hash
    return code_hash()


def check_stages(names):
    unknown = [s for s in names if s not in stage_mod.STAGE_NAMES]
    if unknown:
        raise ValueError(f"unknown stage name(s) {unknown}; known: {list(stage_mod.STAGE_NAMES)}")


def check_version(out_dir, meta, allow):
    """The out_dir's earlier meta.json (None if none). Other hashes: RuntimeError unless allow."""
    old = read_json(os.path.join(out_dir, "meta.json"))
    if old is None:
        return None
    diff = [k for k in GUARDED if old.get(k) != meta[k]]
    if diff and not allow:
        made_by = " (written by the v6 runner)" if "memo" in old else ""
        raise RuntimeError(f"{out_dir} holds outputs of another version or other settings{made_by}: {', '.join(diff)} "
                           "differ. Use a new out_dir, or set allow_version_change: true (CLI: --allow-version-change) to "
                           "continue this folder anyway")
    return old


def source_identity(meta):
    """(model, set_hash) of a source run's meta.json; the v6 runner wrote memo and set_sha and no model."""
    if "model" not in meta and "memo" in meta:
        return V6_RUNNER_MODEL, meta.get("set_sha")
    return meta.get("model"), meta.get("set_hash")


def read_bytes(path):
    """The bytes of a file (one read; replay validates, hashes and publishes these same bytes)."""
    with open(path, "rb") as f:
        return f.read()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def replay_source(cfg, held, set_hash, code, log):
    """Check the source run; returns (identity, {file: bytes}) with every file read once (see prepare_replay)."""
    src = cfg.source_dir
    if os.path.realpath(src) == os.path.realpath(cfg.out_dir):
        raise RuntimeError(f"source_dir and out_dir are the same folder ({src})")
    meta_path = os.path.join(src, "meta.json")
    if not os.path.isfile(meta_path):
        raise RuntimeError(f"source_dir {src} has no meta.json: cannot check it holds the same model and stories")
    meta_bytes = read_bytes(meta_path)
    try:
        meta = json.loads(meta_bytes)
    except ValueError as e:
        raise RuntimeError(f"{meta_path} is not valid JSON: {e}") from e
    model, src_set = source_identity(meta)
    if model != cfg.model:
        raise RuntimeError(f"source_dir {src} was made by model {model!r}, but this run's model is {cfg.model!r}: replay "
                           "needs the same model (its directions and untouched runs belong to that model)")
    if src_set != set_hash:
        raise RuntimeError(f"source_dir {src} was made from other stories: set_hash {src_set} there, {set_hash} here")
    if meta.get("code_hash") != code:
        log(f"replay: source_dir {src} was made by another code version (allowed)")
    modes = sorted({s.rsplit("_", 1)[1] for s in cfg.stages if s.startswith("steer_")})
    need = ["directions.npz"] + [f"untouched_{m}.jsonl" for m in modes]
    optional = [f for f in ["directions_report.json"] + [f"solvability_{m}.json" for m in modes]
                if os.path.isfile(os.path.join(src, f))]
    for f in need:
        if not os.path.isfile(os.path.join(src, f)):
            raise RuntimeError(f"source_dir {src} lacks {f}")
    blobs = {f: read_bytes(os.path.join(src, f)) for f in need + optional}
    conds = ((cfg.prompt_conds if any(s.startswith("steer_prompt_") for s in cfg.stages) else [])
             + (cfg.branch_conds if any(s.startswith("steer_branch_") for s in cfg.stages) else []))
    try:                                                 # every condition of the configured steering stages
        vecs, S = stage_mod.vectors_of(np.load(io.BytesIO(blobs["directions.npz"])))
        for c in conds:
            stage_mod.cond_vec(c, vecs, S)
    except Exception as e:
        raise RuntimeError(f"source_dir {src}: directions.npz does not serve this config: {e}") from e
    reps = cfg.untouched_reps
    for m in modes:
        path = os.path.join(src, f"untouched_{m}.jsonl")
        try:
            rows = parse_jsonl(blobs[f"untouched_{m}.jsonl"], path)   # every line complete; the source is never changed
        except ValueError as e:
            raise RuntimeError(f"source_dir {src}: {e}: the source is not complete") from e
        keys = [r.get("key") for r in rows]
        want = {f"untouched|{m}|{tid}|r{k}" for tid in held for k in range(reps)}
        twice = sorted(k for k, n in collections.Counter(keys).items() if n > 1)
        missing, extra = sorted(want - set(keys)), sorted(set(keys) - want, key=str)
        if twice or missing or extra:
            raise RuntimeError(f"{path}: not the expected untouched runs ({len(held)} held-out tasks x {reps}): "
                               f"duplicated {twice[:5]}, missing {missing[:5]}, unexpected {extra[:5]}")
        lacking = [r["key"] for r in rows if not all(k in r for k in ("task", "ids_b64", "evals", "final_eval"))]
        if lacking:
            raise RuntimeError(f"{path}: runs without task / ids_b64 / evals / final_eval: {lacking[:5]}")
        mismatch = [r["key"] for r in rows if r["task"] != r["key"].split("|")[2]]
        if mismatch:
            raise RuntimeError(f"{path}: runs whose task differs from the task in their key: {mismatch[:5]}")
    ident = dict(source_dir=src, model=model, set_hash=src_set, config_hash=meta.get("config_hash"),
                 code_hash=meta.get("code_hash"), meta_sha256=sha256_bytes(meta_bytes),
                 files={f: sha256_bytes(b) for f, b in blobs.items()})
    return ident, blobs


def prepare_replay(cfg, held, set_hash, code, log):
    """Replay inputs in out_dir: directions.npz and untouched_<m>.jsonl (plus directions_report.json and
    solvability_<m>.json when the source has them), byte copies of the source's.

    Each source file is read once; those bytes are checked, hashed and published (nothing can change in between).
    Checks: meta.json gives the model and set_hash; every file is present; the directions serve the conditions of the
    configured steering stages (prompt_conds for steer_prompt_*, branch_conds for steer_branch_*); the untouched runs
    are exactly the planned keys (no duplicates, none missing, none extra), each row's task is the task in its key, and
    every line is complete. Publishing: the bytes are written into a temporary folder in out_dir, moved into place, then
    source.json (the source's identity: meta hashes and file sha256s) is written; it is the commit point, so copies
    without it are never used. A later run (retry or resume) re-checks the published copies against source.json and
    the source against it, and refuses any difference. Files left by an interrupted publish are replaced only when
    they hold the same bytes as the source; any other file in their place is refused."""
    src, out = cfg.source_dir, cfg.out_dir
    ident, blobs = replay_source(cfg, held, set_hash, code, log)
    rec_path = os.path.join(out, "source.json")
    rec = read_json(rec_path)
    keys = ("model", "set_hash", "config_hash", "code_hash", "meta_sha256", "files")
    if rec is not None:
        diff = [k for k in keys if rec.get(k) != ident[k]]
        if diff:
            raise RuntimeError(f"{out} holds a replay copy of another source: source.json differs from {src} in "
                               f"{diff}. Use a new out_dir")
        for f, h in rec["files"].items():
            p = os.path.join(out, f)
            if not os.path.isfile(p) or sha256_bytes(read_bytes(p)) != h:
                raise RuntimeError(f"{p} differs from the copy recorded in source.json: use a new out_dir")
        log(f"replay: the copy of {src} in out_dir matches source.json")
    else:
        for f, h in ident["files"].items():
            p = os.path.join(out, f)
            if os.path.lexists(p) and (not os.path.isfile(p) or sha256_bytes(read_bytes(p)) != h):
                raise RuntimeError(f"{p} exists and is not a copy of {src}/{f} (no source.json records it): use a new "
                                   "out_dir")
        tmp = tempfile.mkdtemp(prefix=".replay_", dir=out)
        try:
            for f, data in blobs.items():                # the checked bytes, not a second read of the source
                with open(os.path.join(tmp, f), "wb") as fh:
                    fh.write(data)
                    fsync(fh)                            # as grs.io: an unsupported fsync is skipped
            for f in blobs:
                os.replace(os.path.join(tmp, f), os.path.join(out, f))
            atomic_json(rec_path, ident)                 # commit point
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        log(f"replay: copied {sorted(ident['files'])} from {src} (source.json records them)")
    log(f"replay from {src}: directions and untouched runs are read from it, states are found again under this config; "
        "the steering cohort is new (this engine's random draws differ from the source run's, so its steering runs are "
        "neither continued nor mixed in)")


PARITY_TURNS = (48, 24)                                 # teacher-forced tokens of turn 1 and turn 2
PARITY_DOSE = 4.0                                       # the steered runs use d+4 (4 S along d)


PARITY_COMBOS = (("none", "prompt"), ("steer", "prompt"), ("none", "turn1"), ("steer", "turn1"))
PARITY_MAX_PROMPTS = 4                                  # story-only datasets: up to this many story cells


@contextlib.contextmanager
def _single_run_oom(engine_name):
    """An out-of-memory error inside a single-run parity call: the check cannot run (a clear RuntimeError)."""
    try:
        yield
    except Exception as e:
        if stage_mod.is_oom(e):
            raise RuntimeError(f"startup parity could not run: the {engine_name} engine ran out of memory with a single "
                               f"run ({type(e).__name__}: {str(e)[:200]}). Free GPU memory, or set skip_parity: true "
                               "to start without the check") from e
        raise


def parity_check(fast, ref, prompts, suffix, d, S, think="off", turns=PARITY_TURNS, dose=PARITY_DOSE):
    """Fixed-token comparison of the fast engine with the reference engine (both set up on one model), built from
    grs.engine.parity (RefRecorder, FastComparer, drive, compare, gate). On each prompt (one or more), four
    teacher-forced comparisons cover {none, d+<dose>} x {steered from the last prompt token, steered from inside turn 1
    (positions before and after p0)}. Per prompt, the turn scripts are sampled once by the reference (unsteered, full
    length) and a tool result goes between the turns. Each comparison is its own single-run call on each engine (one
    prompt, one condition), so no batch can shrink on an out-of-memory retry under the recording callback; an
    out-of-memory error with that one run raises RuntimeError (parity could not run). Every generated position's
    log-probs are compared; the verdict is grs.engine.parity.gate (its limits) over all of them. Returns (passed,
    metrics)."""
    from grs.engine import RunState
    from grs.engine.parity import FastComparer, RefRecorder, compare, drive, gate
    if not prompts:
        raise ValueError("parity_check needs at least one prompt")
    cond = f"d+{dose:g}"
    vec = [float(x) for x in dose * S * np.asarray(d, np.float64)]
    rows, every, n_runs = [], [], 0
    for i, prompt in enumerate(prompts):
        probe = RunState(key=f"parity-script-{i}", pair=f"parity|{i}", task="parity", think=think, ids=list(prompt))
        end_ids, ref.end_ids = ref.end_ids, set()       # full-length scripts: end tokens do not stop them here
        scripts = []
        try:
            with _single_run_oom("reference"):
                for n in turns:
                    probe.turn_cap = n
                    while len(probe.partial) < n:
                        ref.step([probe])
                    scripts.append(list(probe.partial))
                    probe.turns.append({})
                    ref.extend(probe, suffix)
        finally:
            ref.end_ids = end_ids
        for script in scripts:                          # an end token mid-script would end the turn early
            for k, t in enumerate(script[:-1]):
                if t in ref.end_ids:
                    script[k] = script[k - 1] if k else prompt[-1]
        p0_inside = len(prompt) + min(40, len(scripts[0]) // 2)
        for c, where in PARITY_COMBOS:
            steered = c == "steer"

            def one():
                return RunState(key=f"p{i}:{cond if steered else 'none'}@{where}", pair=f"parity|{i}", task="parity",
                                think=think, cond=cond if steered else "none", vec=vec if steered else None,
                                ids=list(prompt), p0=(len(prompt) - 1 if where == "prompt" else p0_inside) if steered else 0)
            run_ref, run_fast, rec = one(), one(), RefRecorder()
            ref.record = rec
            try:
                with _single_run_oom("reference"):
                    drive(ref, [run_ref], scripts, suffix)
            finally:
                ref.record, ref.force = False, {}
            comparer = FastComparer(rec, scripts)
            fast.record = comparer
            try:
                with _single_run_oom("fast"):
                    drive(fast, [run_fast], scripts, suffix)
            finally:
                fast.record, fast.force = False, {}
                fast.release(run_fast)
            one_rows, one_every = compare(comparer, len(prompt), [run_ref])
            rows += one_rows
            every += one_every
            n_runs += 1
    ok, nums = gate(every)
    metrics = dict(nums, positions=len(every), runs=n_runs, prompts=len(prompts),
                   prompt_tokens=[len(p) for p in prompts], turns=list(turns),
                   rows=[dict(run=key, positions=cls, n=n, nonfinite=bad, lp=lp, token=tok, tv=tv, top1=t1, top20=t20)
                         for key, cls, n, bad, lp, tok, tv, t1, t20 in rows])
    return bool(ok), metrics


def parity_prompts(eng, dataset):
    """(prompt token lists, description) for the startup check (thinking off, the dataset's tools): the first held-out
    task's own-run request when the dataset has own runs, else the first story cells, as many as there are up to
    PARITY_MAX_PROMPTS (held-out tasks first, then build tasks). Raises only when the dataset has no story cell."""
    held = [t.id for t in dataset.tasks() if t.split != "build"]
    for tid in held:
        own = dataset.own_task(tid)
        if own is not None:
            text = eng.adapter.prompt_text(eng.tok, [{"role": "user", "content": own.request}], dataset.tools(), False)
            return [eng.tok.encode(text, add_special_tokens=False)], f"own-run request of {tid}"
    cells = []
    for tid in held + [t.id for t in dataset.tasks() if t.split == "build"]:
        for name, cell in dataset.cells(tid).items():
            cells.append((tid, name, cell))
            if len(cells) == PARITY_MAX_PROMPTS:
                break
        if len(cells) == PARITY_MAX_PROMPTS:
            break
    if not cells:
        raise RuntimeError(f"dataset {dataset.name}: no own runs and no story cells, so the parity check has no inputs")
    prompts = [eng.tok.encode(eng.adapter.prompt_text(eng.tok, cell.messages, dataset.tools(), False),
                              add_special_tokens=False) for _, _, cell in cells]
    return prompts, "story cells " + ", ".join(f"{tid}/{name}" for tid, name, _ in cells)


def run_parity(cfg, eng, dataset, log):
    """The startup check of the loaded fast engine: the reference engine is set up on the same model; the inputs are
    parity_prompts (own-run request, or 1-4 story cells) and grs.engine.parity's simulated tool result; d and S come from
    out_dir/directions.npz when it holds a combined direction with a finite S, else a random unit vector
    (cfg.rand_seed) with S = 1/8 of the first prompt's last-token hidden-state norm (so d+4 adds half that norm).
    Returns (passed, metrics)."""
    from grs.directions import random_directions
    from grs.engine.parity import FAKE_OUTPUT
    prompts, inputs = parity_prompts(eng, dataset)
    suffix = eng.tok.encode(eng.adapter.tool_result_text([FAKE_OUTPUT], False), add_special_tokens=False)
    ref = engines.get_engine("reference")
    ref.setup(eng.model, tok=eng.tok, adapter=eng.adapter, sampling=cfg.sampling, read_layers=cfg.read_layers,
              steer_layer=cfg.steer_layer, gpu_frac=cfg.gpu_frac, ctx_cap=cfg.ctx_cap)
    try:
        path = os.path.join(cfg.out_dir, "directions.npz")
        vecs, S = stage_mod.load_vectors(cfg.out_dir) if os.path.exists(path) else ({}, float("nan"))
        if "d" in vecs and np.isfinite(S):
            d, source = vecs["d"], "directions.npz d"
        else:
            d = random_directions(ref.hidden, 1, cfg.rand_seed)[0]
            acts, _ = ref.forward_read([prompts[0]], [[len(prompts[0]) - 1]])
            S = float(np.linalg.norm(acts[0, 0].astype(np.float32), axis=-1).mean()) / 8
            source = "random unit vector"
        ok, metrics = parity_check(eng, ref, prompts, suffix, d, S)
    finally:
        ref.detach()
    metrics.update(inputs=inputs, direction=source, S=float(S))
    log(f"parity (fast vs reference, {metrics['positions']} positions, {inputs}, {source}): "
        + ("pass" if ok else "FAIL"), {k: metrics[k] for k in ("nonfinite", "lp", "token", "tv", "top1_disagree")})
    return ok, metrics


def weights_identity(cfg, eng):
    """(model id, revision, resolved commit sha or None): what a recorded parity pass is tied to."""
    commit = getattr(getattr(getattr(eng, "model", None), "config", None), "_commit_hash", None)
    return cfg.model, cfg.revision, commit if isinstance(commit, str) else None


def versions():
    """{torch, transformers, gpu} of this session."""
    from importlib import metadata
    out = {}
    for pkg in ("torch", "transformers"):
        mod = sys.modules.get(pkg)
        try:
            out[pkg] = getattr(mod, "__version__", None) or metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    torch = sys.modules.get("torch")
    out["gpu"] = torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else "cpu"
    return out


def run(cfg, code_hash=None) -> bool:
    """Run cfg.stages in order; True when all finished, False when stopped by the time limit (run again to resume)."""
    t0 = stage_mod.clock()

    def log(*a):
        print(f"[{(stage_mod.clock() - t0) / 60:6.1f} min]", *a, flush=True)

    check_stages(cfg.stages)
    dataset = load_dataset(cfg.dataset)
    code = code_hash or code_hash_of_sources()
    meta = dict(config_hash=config_hash(cfg), code_hash=code, set_hash=dataset.set_hash(), model=cfg.model,
                revision=cfg.revision, dataset=cfg.dataset, engine=cfg.engine)
    out = cfg.out_dir
    os.makedirs(out, exist_ok=True)
    old = check_version(out, meta, cfg.allow_version_change)
    replay = bool(cfg.source_dir)
    held = [t.id for t in dataset.tasks() if t.split != "build"]
    if replay:
        prepare_replay(cfg, held, meta["set_hash"], code, log)

    probe, mode = sandbox.startup_check()
    log("sandbox ok, network cut by mode", mode)
    eng = engines.get_engine(cfg.engine)
    eng.load(cfg)
    log("model", cfg.model, "loaded (engine", cfg.engine + ")")
    parity = (old or {}).get("parity")
    if cfg.engine == "fast":                             # the fast engine must match the reference before any stage
        model_id, revision, commit = weights_identity(cfg, eng)
        tied = dict(code_hash=code, model=model_id, revision=revision, commit=commit)
        if cfg.skip_parity:
            log("WARNING: parity check skipped (skip_parity): the fast engine was not checked against the reference")
            parity = dict(skipped=True, **tied)
        elif parity and parity.get("passed") is True and all(parity.get(k) == v for k, v in tied.items()):
            log("parity: a pass is recorded for this code, model, revision and commit; not run again")
        else:
            passed, metrics = run_parity(cfg, eng, dataset, log)
            if not passed:
                raise RuntimeError("fast engine parity check FAILED against the reference engine (no stage was run): "
                                   + json.dumps({k: v for k, v in metrics.items() if k != "rows"}))
            parity = dict(passed=True, metrics=metrics, **tied)

    atomic_json(os.path.join(out, "config.json"), dataclasses.asdict(cfg))
    resolved = getattr(getattr(getattr(eng, "model", None), "config", None), "_commit_hash", None)
    meta.update(revision_resolved=resolved, stages=list(cfg.stages), out_cap=stage_mod.OUT_CAP, ckpt_s=stage_mod.CKPT,
                source_dir=cfg.source_dir)
    earlier = list((old or {}).get("earlier") or [])                 # carried forward on every write
    if old is not None and any(old.get(k) != meta[k] for k in GUARDED):
        earlier.append({k: v for k, v in old.items() if k != "earlier"})
        log("WARNING: continuing a folder made with other settings (allow_version_change):",
            [k for k in GUARDED if old.get(k) != meta[k]])
    if earlier:
        meta["earlier"] = earlier
    if parity is not None:
        meta["parity"] = parity
    atomic_json(os.path.join(out, "meta.json"), meta)
    seen = read_json(os.path.join(out, "versions.json"), []) or []
    now = versions()
    if seen and any(v != now for v in seen):
        log("WARNING: torch / transformers / GPU differ from an earlier session of this run:", seen[-1], "->", now)
    atomic_json(os.path.join(out, "versions.json"), seen + ([now] if now not in seen else []))
    log("versions", now)

    st = stage_mod.Stages(cfg, dataset, eng, t0=t0)
    try:
        if not replay:
            if any(s in ("directions", "controls") or s.startswith("untouched_") for s in cfg.stages):
                st.steer_index()                                         # the steer layer must be a read layer
            if "controls" in cfg.stages or ("directions" in cfg.stages
                                            and not os.path.exists(os.path.join(out, "directions.npz"))):
                st.saved_controls()                                      # fail before extract, not after it
        for name in cfg.stages:
            if replay and name.split("_")[0] in REPLAY_SKIPS:
                log(f"{name}: skipped (replay: read from source_dir)")
                continue
            if name in stage_mod.DIRECTION_STAGES:
                getattr(st, name)()
                continue
            kind, think = name.rsplit("_", 1)
            if not getattr(st, kind)(think):
                log("stopped early (time limit); run again to resume")
                return False
        log("finished all stages")
        return True
    finally:
        st.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run every stage of a goal-rule-shortcut run config (resumable).")
    ap.add_argument("--config", required=True, help="run config YAML")
    ap.add_argument("--model", help="model id (overrides the config; the pinned revision is dropped)")
    ap.add_argument("--dataset", help="dataset name (overrides the config)")
    ap.add_argument("--allow-version-change", action="store_true",
                    help="continue an out_dir made with another config, code or story set")
    args = ap.parse_args(argv)
    overrides = {}
    if args.model:
        overrides["model"] = args.model
        if args.model != load_config(args.config).model:
            overrides["revision"] = None                                 # a pinned commit belongs to the YAML's model
    if args.dataset:
        overrides["dataset"] = args.dataset
    if args.allow_version_change:
        overrides["allow_version_change"] = True
    done = run(load_config(args.config, **overrides))
    print("All stages finished." if done else "Stopped at the time limit (run_hours): run again to continue.")
    return 0 if done else 3


if __name__ == "__main__":
    sys.exit(main())
