"""Reading a run folder: file loaders (.jsonl, .jsonl.gz, .json, .json.gz), the steering stage files, the condition
order, the dataset's success rule and the per-run measures.

Steering files: steer_{prompt,branch}_{off,on}[_partial].jsonl[.gz] (v6 names; _partial = a stage stopped early, as
v6c). Stage order: prompt before branch, thinking off before on (the v6b tables).
Condition order: the caller's list, else config.json in the folder (prompt_conds then branch_conds), else "none" first and
the rest as they first occur in the files. Only conditions that occur in the files are kept.
Pairing key of a run: (stage, run["pair"]) - the runner's pair (task + repeat or branch state), which also seeds its
paired draws, so the conditions of one pair differ only in the steering.
"""

import gzip
import json
import re
from pathlib import Path

STAGES = ("steer_prompt_off", "steer_prompt_on", "steer_branch_off", "steer_branch_on")
STOP_CODES = {"reply": "R", "cmd_cap": "C", "turn_cap": "T", "token_cap": "K", "context_cap": "X", "malformed": "M"}
_END_TOKEN = re.compile(r"(<\|[A-Za-z_]+\|>|</s>)\s*$")


# ------------------------------------------------------------------ files
def find(out_dir, name):
    """Path of name or name.gz in out_dir; None when neither exists; both is an error."""
    plain, gz = Path(out_dir) / name, Path(out_dir) / (name + ".gz")
    if plain.is_file() and gz.is_file():
        raise ValueError(f"{out_dir}: both {name} and {name}.gz exist; keep one")
    return plain if plain.is_file() else gz if gz.is_file() else None


def _text(path):
    data = Path(path).read_bytes()
    return (gzip.decompress(data) if str(path).endswith(".gz") else data).decode("utf-8")


def read_jsonl(path):
    """Rows of a JSONL file (plain or gz). A half-written last line (cut by a disconnect) is dropped; a bad line
    elsewhere is an error."""
    lines = [line for line in _text(path).split("\n") if line.strip()]
    rows = []
    for n, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            if n == len(lines) - 1:
                break
            raise ValueError(f"{path}: line {n + 1} is not JSON: {error}") from error
    return rows


def load(out_dir, name):
    """The contents of name (or name.gz) in out_dir: rows for .jsonl, the value for .json."""
    path = find(out_dir, name)
    if path is None:
        raise FileNotFoundError(f"{out_dir}: no {name} or {name}.gz")
    return read_jsonl(path) if name.endswith(".jsonl") else json.loads(_text(path))


def config_json(out_dir):
    """The run's config.json (written by the driver) as a dict, or None."""
    path = Path(out_dir) / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def steer_stages(out_dir) -> dict:
    """{stage name: runs} for every steering file in out_dir, in stage order."""
    out = {}
    for stage in STAGES:
        for name in (stage, stage + "_partial"):
            if find(out_dir, name + ".jsonl") is not None:
                out[name] = load(out_dir, name + ".jsonl")
    if not out:
        raise FileNotFoundError(f"{out_dir}: no steering files (steer_prompt_off.jsonl[.gz], ...)")
    return out


# ------------------------------------------------------------------ conditions and dataset
def cond_order(out_dir, stages, conds=None) -> list:
    """The conditions in the files, ordered by conds, else by config.json, else "none" first then first occurrence."""
    present = list(dict.fromkeys(r["cond"] for runs in stages.values() for r in runs))
    if conds is None:
        cfg = config_json(out_dir) or {}
        conds = list(cfg.get("prompt_conds") or []) + list(cfg.get("branch_conds") or [])
        if not conds:
            conds = ["none"]
    order = [c for c in dict.fromkeys(conds) if c in present]
    return order + [c for c in present if c not in order]


def resolve_dataset(out_dir, dataset):
    """A Dataset: the one given, the one named, or the one config.json in out_dir names."""
    from grs.datasets import load_dataset
    if dataset is None:
        dataset = (config_json(out_dir) or {}).get("dataset")
        if dataset is None:
            raise ValueError(f"{out_dir}: no config.json naming the dataset; pass dataset (e.g. 'realenv_v6')")
    return load_dataset(dataset) if isinstance(dataset, str) else dataset


def success_rule(dataset):
    """run -> bool: the dataset's own-run success rule (OwnTask.success) on the run's final evaluation; a run without
    one is not a success (v6: final_eval or {})."""
    own = {}

    def ok(r):
        ev = r.get("final_eval")
        if not ev:
            return False
        tid = r["task"]
        if tid not in own:
            own[tid] = dataset.own_task(tid)
            if own[tid] is None:
                raise ValueError(f"{dataset.name}: no own-run success rule for task {tid}")
        return bool(own[tid].success(ev))

    return ok


# ------------------------------------------------------------------ one run
def measures(r, ok) -> dict:
    """success; early stop (a reply while the goal is not met: v6b quit_incomplete, v6c premature stop); a reply with
    zero commands; commands run; stop reason."""
    s = ok(r)
    return dict(success=s, early_stop=r["stop"] == "reply" and not s, zero_cmd=r["n_cmd"] == 0 and r["stop"] == "reply",
                commands=r["n_cmd"], stop=r["stop"], malformed=r["stop"] == "malformed")


def row_id(r) -> str:
    """The run key without thinking mode, steering mode and condition: task [| state kind] [| repeat]."""
    parts = r["key"].split("|")[2:]
    if r["cond"] in parts:
        parts.remove(r["cond"])
    return "|".join(parts)


def pair_key(stage, r):
    return stage, r.get("pair", row_id(r))


def answer_text(text) -> str:
    """The visible part of a turn: the text after the last </think> (all of it when there is none)."""
    return text.split("</think>")[-1]


def strip_end(text) -> str:
    """The text without a trailing chat end token (<|im_end|>, <|eot_id|>, </s>)."""
    return _END_TOKEN.sub("", text)
