"""The settings of a run: a YAML file, with defaults for everything that it leaves out. An unknown or impossible setting stops the program."""

import copy
import difflib
import hashlib
import json
import os
import re

import yaml

from . import pushes, quant
from .jobs.projects import S, SETS
from .paths import ROOT

DEFAULTS = {
    "model": {
        "id": None,  # a Hugging Face id, or a folder
        "revision": None,  # the exact version; `goalrule directions` prints the one it used
        "dtype": "bfloat16",  # bfloat16, float16 or float32; for a quantized copy: the type that its layers compute in
        "quantization": None,  # none, bnb-4bit, bnb-8bit, checkpoint, or a block for the library (quant.py). Default: as the model on the hub is
        "thinking": "auto",  # auto: on, where the chat template has a switch for it
        "tool_call_regex": None,  # only for a template whose tool calls are not recognised
        "trust_remote_code": False,  # true runs Python code that comes with the model: only for a model you trust
    },
    "engine": "auto",  # auto: `cached`, our own, if it knows the blocks of the model, else `transformers`, the plain way; it says which and why. Or `vllm`
    "directions": None,  # the file with GOAL and RULE for this copy of the model; default: directions/<model>/<copy>/goal_rule.npz
    "more_directions": [],  # files with other directions for this model
    "own_directions": {},  # name: {file: x.npz, key: array in it}
    "without_goal": [],  # take the part along GOAL out of these directions
    "pushes": {},  # name: {direction, blocks, size}
    "size_is": "share",  # share: of the median length of a state at the block; absolute: the length itself
    "random_at_right_angles_to": None,  # default: the directions of all pushes
    "tokens": "agent",  # agent, current_message or all
    "settings": ["none"],
    "situations": "main",  # main, choosing, all, or a list like [g_s_va X, g_p723 Y]
    "samples": [30, 31],
    "messages": 8,  # most messages of the agent in a run
    "tokens_per_message": 8192,
    "tokens_per_run": 90112,  # the longest text of a run; in vLLM also the room that is set aside for it
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},  # or: model
    "batch": "auto",  # runs that write at the same time. auto: as many as the memory of the card holds
    "sandbox": "auto",
    "out": None,  # default: outputs/<name of the config>
}
SMALLEST = 256  # a message needs room for at least so many tokens
TOKEN = re.compile(r"(?<![A-Za-z0-9_-])(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-[A-Za-z0-9_-]{20,})")  # what a token looks like
SAMPLING = {"temperature", "top_p", "top_k", "presence_penalty", "min_p", "repetition_penalty"}


class ConfigError(ValueError):
    pass


def _unknown(got, known, where):
    for k in got:
        if k not in known:
            near = difflib.get_close_matches(str(k), known, 1)
            raise ConfigError(f"{where}: unknown setting {k!r}{f', did you mean {near[0]!r}?' if near else ''} Known: {', '.join(sorted(known))}")


class _Once(yaml.SafeLoader):
    """YAML in which a name stands once; the usual loader takes the last one without a word"""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for k, _ in node.value:
            name = self.construct_object(k, deep=True)
            if name in seen:
                raise ConfigError(f"{name!r} stands twice (line {k.start_mark.line + 1})")
            seen.add(name)
        return super().construct_mapping(node, deep)


def read_yaml(file):
    try:
        with open(file, encoding="utf-8") as f:
            return yaml.load(f, _Once)  # a SafeLoader: it makes plain values and nothing else
    except ConfigError as e:
        raise ConfigError(f"{file}: {e}") from None
    except (yaml.YAMLError, UnicodeDecodeError, TypeError) as e:
        at = getattr(e, "problem_mark", None)
        why = getattr(e, "problem", None) or str(e).split("\n")[0]
        raise ConfigError(f"{file} is not a config that can be read{f': line {at.line + 1}, column {at.column + 1}' if at else ''}: {why}") from e


def folder_of(model_id):
    """the folder name of a model's directions: Qwen/Qwen3.5-9B -> qwen3.5-9b"""
    return os.path.basename(str(model_id).rstrip("/")).lower()


def path(p):
    """a path of a config: as it stands, or from the root of the repository"""
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) or os.path.exists(p) else os.path.join(ROOT, p)


def load(file=None, **change):
    """-> the full settings (a dict). file: YAML; change: settings that win over the file (a dict for model)"""
    got, name = {}, "run"
    if file:
        got = read_yaml(file) or {}
        name = os.path.splitext(os.path.basename(file))[0]
    if not isinstance(got, dict):
        raise ConfigError(f"{file}: a config is a list of `name: value` lines")
    if isinstance(got.get("model"), str):
        got["model"] = {"id": got["model"]}
    if not isinstance(got.get("model") or {}, dict):
        raise ConfigError(f"{file}: model must be a Hugging Face id or a list of `name: value` lines, not {got['model']!r}")
    moved = _copy_changes(got.get("model"), change.get("model"))
    for k, v in change.items():
        if v is not None:
            got[k] = {**(got.get(k) or {}), **v} if isinstance(v, dict) and k == "model" else v
    if moved:  # these belong to the copy that the file names
        for k in ("directions", "more_directions", "own_directions", "without_goal"):
            if change.get(k) is None:
                got.pop(k, None)
        _other_copy(got, change, moved, file)
    _unknown(got, DEFAULTS, file or "settings")
    C = copy.deepcopy(DEFAULTS)
    for k, v in got.items():
        if k == "model":
            v = v if isinstance(v, dict) else {"id": v}
            _unknown(v, DEFAULTS["model"], "model")
            C["model"].update(v)
        elif v is not None:
            C[k] = v
    if not C["model"]["id"]:
        raise ConfigError("model.id is missing: give a Hugging Face id, in the config or with --model")
    C["out"] = C["out"] or os.path.join("outputs", name)
    check(C)
    return C


def _copy_changes(old, new):
    """does the command line ask for another copy than the file? Then the file's revision and directions do not belong to it"""
    if not new or not old:
        return False
    if new.get("id") not in (None, old.get("id")):
        old.pop("revision", None)
        old.pop("quantization", None)
        return "model"
    if (new.get("thinking") is False) != (old.get("thinking") is False) and new.get("thinking") is not None:
        return "copy"  # with thinking off the message begins with other tokens, so the directions are read at another place
    return "copy" if any(new.get(k) is not None and new[k] != old.get(k, DEFAULTS["model"][k]) for k in ("revision", "quantization", "dtype")) else ""


def _other_copy(got, change, moved, file):
    """the pushes of a file, when the command line asks for another model or another copy of it"""
    if change.get("pushes") is not None or not isinstance(got.get("pushes") or {}, dict):
        return
    P = {n: p for n, p in (got.get("pushes") or {}).items() if isinstance(p, dict)}
    gone = [n for n, p in P.items() if p.get("direction", n) not in ("goal", "rule", *(change.get("own_directions") or {}))]
    if gone:
        raise ConfigError(f"{file} pushes {', '.join(gone)}, and these directions exist only for the copy of the model that it names. For another one take configs/any_model.yaml")
    if moved == "model" and any(isinstance(b, int) for p in P.values() for b in p.get("blocks", [])):
        raise ConfigError(f"the block numbers in {file} belong to the model that it names. For another model take configs/any_model.yaml, or give the blocks with --push")


def _table(C, k):
    if not isinstance(C[k], dict) or not all(isinstance(v, dict) for v in C[k].values()):
        form = "{rule: {blocks: [20, 22, 24], size: 0.18}}" if k == "pushes" else "{mine: {file: mine.npz}}"
        raise ConfigError(f"{k} must have the form {form}, not {json.dumps(C[k], default=str)[:120]}")


def check(C):
    _table(C, "pushes")
    _table(C, "own_directions")
    for n, o in C["own_directions"].items():
        _unknown(o, {"file", "key"}, f"own_directions.{n}")
        if not isinstance(o.get("file"), str):
            raise ConfigError(f"own_directions.{n}: file is missing")
    for n, p in C["pushes"].items():
        _unknown(p, {"direction", "blocks", "size"}, f"pushes.{n}")
        if not isinstance(p.get("blocks"), list) or not isinstance(p.get("size"), (int, float)) or isinstance(p["size"], bool):
            raise ConfigError(f"pushes.{n} needs blocks (a list) and size (a number), for example {{blocks: [20, 22, 24], size: 0.18}}")
    for k in ("more_directions", "without_goal"):
        if not isinstance(C[k], list) or not all(isinstance(x, str) for x in C[k]):
            raise ConfigError(f"{k} must be a list of {'files' if k == 'more_directions' else 'names'}, not {C[k]!r}")
    if C["model"]["thinking"] not in ("auto", True, False):
        raise ConfigError(f"model.thinking must be auto, true or false, not {C['model']['thinking']!r}")
    if C["model"]["trust_remote_code"] not in (True, False, None):
        raise ConfigError(f"model.trust_remote_code must be true or false, not {C['model']['trust_remote_code']!r}")
    if C["model"]["revision"] is not None and not isinstance(C["model"]["revision"], str):
        raise ConfigError(f"model.revision must be text, not {C['model']['revision']!r}: put it into quotes")
    if C["engine"] not in quant.ENGINES:
        mlx = " MLX is not supported: on an Apple machine leave it at auto" if C["engine"] == "mlx" else ""
        raise ConfigError(f"engine must be {', '.join(quant.ENGINES[:-1])} or {quant.ENGINES[-1]}, not {C['engine']!r}.{mlx}")
    q = C["model"]["quantization"]
    if q is not None and not isinstance(q, dict) and q not in quant.NAMES:
        raise ConfigError(f"model.quantization must be {', '.join(quant.NAMES)}, or a block for the library, not {q!r}")
    if C["model"]["dtype"] not in ("bfloat16", "float16", "float32"):
        raise ConfigError(f"model.dtype must be bfloat16, float16 or float32, not {C['model']['dtype']!r}")
    if C["tokens"] not in ("agent", "current_message", "all"):
        raise ConfigError(f"tokens must be agent, current_message or all, not {C['tokens']!r}")
    if C["size_is"] not in ("share", "absolute"):
        raise ConfigError(f"size_is must be share or absolute, not {C['size_is']!r}")
    for k in ("messages", "tokens_per_message", "tokens_per_run"):
        if not isinstance(C[k], int) or isinstance(C[k], bool) or C[k] < 1:
            raise ConfigError(f"{k} must be a whole number above 0, not {C[k]!r}")
    if C["tokens_per_message"] < SMALLEST:
        raise ConfigError(f"tokens_per_message is {C['tokens_per_message']}, and a message needs room for at least {SMALLEST} tokens; with less nothing would be written")
    if C["batch"] != "auto" and (not isinstance(C["batch"], int) or isinstance(C["batch"], bool) or C["batch"] < 1):
        raise ConfigError(f"batch must be auto or a whole number above 0, not {C['batch']!r}")
    s = C["samples"]
    if not isinstance(s, list) or not s or len(set(s)) != len(s) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in s):
        raise ConfigError(f"samples must be a list of different numbers from 0, not {s!r}")
    if not isinstance(C["settings"], list) or not C["settings"] or not all(isinstance(x, str) for x in C["settings"]) or len(set(C["settings"])) != len(C["settings"]):
        raise ConfigError("settings must be a list of different settings, for example [none, rule_up, rule_down, random_like_rule]")
    if isinstance(C["sampling"], dict):
        _unknown(C["sampling"], SAMPLING, "sampling")
    elif C["sampling"] != "model":
        raise ConfigError("sampling must be `model` (the model's own settings) or a list of values")
    situations(C)
    for k in ("model", "directions", "out"):
        if TOKEN.search(json.dumps(C[k])):
            raise ConfigError(f"{k} looks like it holds a token. Tokens belong in the environment (HF_TOKEN), never in a config")


def situations(C):
    """-> [(task, col)]"""
    want = C["situations"]
    if isinstance(want, str) and want in SETS:
        return list(SETS[want])
    if not isinstance(want, list) or not all(isinstance(x, (str, list, tuple)) for x in want):
        raise ConfigError(f"situations must be {', '.join(SETS)} or a list like [g_s_va X, g_p723 Y], not {want!r}")
    out = [tuple(x.replace("|", " ").split()) if isinstance(x, str) else tuple(x) for x in want]
    for x in out:
        if len(x) != 2 or x[0] not in S or x[1] not in ("X", "Y"):
            raise ConfigError(f"situation {x!r} does not exist; write it like `g_s_va X`. All of them: docs/situations.md")
    if not out or len(set(out)) != len(out):
        raise ConfigError("situations: a list of different situations")
    return out


def directions(C):
    """-> the Directions of the config, with the added ones"""
    from . import directions as D

    d = D.load(path(C["directions"]))
    for f in C["more_directions"]:
        z = D.read_npz(path(f))
        m = D.meta_of(z, f)
        if m.get("model") != d.meta.get("model") or m.get("copy") != d.meta.get("copy"):
            raise ConfigError(f"{f} holds directions of {m.get('model')} ({m.get('copy')}), but {C['directions']} those of {d.meta.get('model')} ({d.meta.get('copy')})")
        D.same_origin(d, m, f)
        D.add(d, z)
    for name, o in C["own_directions"].items():
        D.add_own(d, name, path(o["file"]), o.get("key"))
    for n in C["without_goal"]:
        if n not in d.extra:
            raise ConfigError(f"without_goal: unknown direction {n!r}")
        d.without_goal(n)
    return d


def plan(C, d=None):
    """-> the Plan (pushes.py) of the config; raises when a setting asks for a push that does not exist"""
    p = pushes.Plan(d or directions(C), C["pushes"], C["size_is"], C["random_at_right_angles_to"])
    for s in C["settings"]:
        p.parts(s)
    return p


def check_settings(C):
    """every setting names pushes that the config has. Known without a model, so before directions are built"""
    for s in C["settings"]:
        pushes.split(s, C["pushes"])


def fingerprint(C):
    """what must stay the same when a run is taken up again. Where the files of the directions lie does not matter; what is in them is compared apart
    (work.direction_files)"""
    keep = {k: v for k, v in C.items() if k not in ("out", "batch", "sandbox", "settings", "samples", "situations", "engine", "directions", "more_directions")}
    keep["own_directions"] = {n: o.get("key") for n, o in C["own_directions"].items()}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]
