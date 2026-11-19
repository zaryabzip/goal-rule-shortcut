"""Driver: run every stage of a run config in order, resumable from its output folder (e.g. on Google Drive).

    python -m grs.run --config configs/X.yaml [--model M] [--dataset D] [--allow-version-change]

The notebook calls run(cfg, code_hash=CODE_HASH). Order of work:
  1. checks that need no model: stage names; the version guard (an out_dir whose meta.json has another config_hash,
     code_hash or set_hash is refused unless allow_version_change); replay (source_dir): its meta.json must name the
     same model and set_hash (another code_hash is fine), and its directions and untouched runs are copied in
  2. the sandbox check (grs.sandbox.startup_check), then the model through the engine named by cfg.engine
  3. config.json (dataclasses.asdict of the config), meta.json (config_hash, code_hash, set_hash, model, revision) and
     versions.json (torch, transformers, GPU of every session)
  4. cfg.stages in order (grs/stages.py); False as soon as one stops at run_hours (run again to continue)
Replay skips extract, directions, controls and untouched: the steering cohort is new (this engine's random draws differ
from the source run's, so the source's own steering runs are neither continued nor mixed in).
A meta.json written by the v6 runner (memo, set_sha) is read as model Qwen/Qwen3-8B with set_hash = set_sha.
"""

import argparse
import dataclasses
import os
import shutil
import sys

from grs import engine as engines
from grs import sandbox
from grs import stages as stage_mod
from grs.config import config_hash, load_config
from grs.datasets import load_dataset
from grs.io import atomic_json, read_json, read_jsonl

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


def check_source(cfg, set_hash, code, log):
    src = cfg.source_dir
    meta = read_json(os.path.join(src, "meta.json"))
    if meta is None:
        raise RuntimeError(f"source_dir {src} has no meta.json: cannot check it holds the same model and stories")
    model, src_set = source_identity(meta)
    if model != cfg.model:
        raise RuntimeError(f"source_dir {src} was made by model {model!r}, but this run's model is {cfg.model!r}: replay "
                           "needs the same model (its directions and untouched runs belong to that model)")
    if src_set != set_hash:
        raise RuntimeError(f"source_dir {src} was made from other stories: set_hash {src_set} there, {set_hash} here")
    if meta.get("code_hash") != code:
        log(f"replay: source_dir {src} was made by another code version (allowed)")


def copy_source(cfg, held, log):
    """Copy directions and untouched runs from source_dir into out_dir (never overwriting) and check them."""
    src, out = cfg.source_dir, cfg.out_dir
    modes = sorted({s.rsplit("_", 1)[1] for s in cfg.stages if s.startswith("steer_")})
    need = ["directions.npz"] + [f"untouched_{m}.jsonl" for m in modes]
    for f in need + ["directions_report.json"] + [f"solvability_{m}.json" for m in modes]:
        if os.path.exists(os.path.join(src, f)) and not os.path.exists(os.path.join(out, f)):
            tmp = os.path.join(out, f + ".copy")
            shutil.copyfile(os.path.join(src, f), tmp)
            os.replace(tmp, os.path.join(out, f))
    for f in need:
        if not os.path.exists(os.path.join(out, f)):
            raise RuntimeError(f"source_dir {src} lacks {f}")
    for m in modes:
        n, want = len(read_jsonl(os.path.join(out, f"untouched_{m}.jsonl"))), len(held) * cfg.untouched_reps
        if n != want:
            raise RuntimeError(f"untouched_{m}.jsonl from source_dir {src} has {n} runs, expected {want} "
                               f"({len(held)} held-out tasks x {cfg.untouched_reps})")
    log(f"replay from {src}: directions and untouched runs are read from it, states are found again under this config; "
        "the steering cohort is new (this engine's random draws differ from the source run's, so its steering runs are "
        "neither continued nor mixed in)")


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
        check_source(cfg, meta["set_hash"], code, log)
        copy_source(cfg, held, log)

    probe, mode = sandbox.startup_check()
    log("sandbox ok, network cut by mode", mode)
    eng = engines.get_engine(cfg.engine)
    eng.load(cfg)
    log("model", cfg.model, "loaded (engine", cfg.engine + ")")

    atomic_json(os.path.join(out, "config.json"), dataclasses.asdict(cfg))
    resolved = getattr(getattr(getattr(eng, "model", None), "config", None), "_commit_hash", None)
    meta.update(revision_resolved=resolved, stages=list(cfg.stages), out_cap=stage_mod.OUT_CAP, ckpt_s=stage_mod.CKPT,
                source_dir=cfg.source_dir)
    if old is not None and any(old.get(k) != meta[k] for k in GUARDED):
        meta["earlier"] = (old.get("earlier") or []) + [{k: v for k, v in old.items() if k != "earlier"}]
        log("WARNING: continuing a folder made with other settings (allow_version_change):",
            [k for k in GUARDED if old.get(k) != meta[k]])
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
