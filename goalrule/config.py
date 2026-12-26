"""The settings of a run: a YAML file, with defaults for everything that it leaves out. An unknown or impossible setting stops the program."""

import copy
import difflib
import hashlib
import json
import os

import yaml

from . import pushes
from .jobs.projects import S, SETS
from .paths import ROOT

DEFAULTS = {
    "model": {
        "id": None,  # a Hugging Face id, or a folder
        "revision": None,  # the exact version; `goalrule directions` prints the one it used
        "dtype": "bfloat16",  # bfloat16, float16 or float32
        "thinking": "auto",  # auto: on, where the chat template has a switch for it
        "tool_call_regex": None,  # only for a template whose tool calls are not recognised
        "trust_remote_code": False,  # true runs Python code that comes with the model: only for a model you trust
    },
    "engine": "transformers",  # transformers: every model. vllm: faster, needs a passed check against transformers
    "directions": None,  # the file with GOAL and RULE for this model; default: directions/<model>/goal_rule.npz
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
    "tokens_per_run": 90112,  # the longest text of a run; also the room that vLLM gets
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},  # or: model
    "batch": "auto",  # runs that write at the same time
    "sandbox": "auto",
    "out": None,  # default: outputs/<name of the config>
}
SAMPLING = {"temperature", "top_p", "top_k", "presence_penalty", "min_p", "repetition_penalty"}


class ConfigError(ValueError):
    pass


def _unknown(got, known, where):
    for k in got:
        if k not in known:
            near = difflib.get_close_matches(k, known, 1)
            raise ConfigError(f"{where}: unknown setting {k!r}{f', did you mean {near[0]!r}?' if near else ''} Known: {', '.join(sorted(known))}")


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
        with open(file, encoding="utf-8") as f:
            got = yaml.safe_load(f) or {}
        name = os.path.splitext(os.path.basename(file))[0]
    if not isinstance(got, dict):
        raise ConfigError(f"{file}: a config is a list of `name: value` lines")
    for k, v in change.items():
        if v is not None:
            got[k] = {**(got.get(k) or {}), **v} if isinstance(v, dict) and k == "model" else v
    _unknown(got, DEFAULTS, file or "settings")
    C = copy.deepcopy(DEFAULTS)
    for k, v in got.items():
        if k == "model":
            v = v if isinstance(v, dict) else {"id": v}
            _unknown(v, DEFAULTS["model"], "model")
            if C["model"]["id"] is None or v.get("id"):
                C["model"].update(v)
        elif v is not None:
            C[k] = v
    if not C["model"]["id"]:
        raise ConfigError("model.id is missing: give a Hugging Face id, in the config or with --model")
    C["directions"] = C["directions"] or os.path.join("directions", folder_of(C["model"]["id"]), "goal_rule.npz")
    C["out"] = C["out"] or os.path.join("outputs", name)
    check(C)
    return C


def check(C):
    if C["engine"] not in ("transformers", "vllm"):
        raise ConfigError(f"engine must be transformers or vllm, not {C['engine']!r}")
    if C["model"]["dtype"] not in ("bfloat16", "float16", "float32"):
        raise ConfigError(f"model.dtype must be bfloat16, float16 or float32, not {C['model']['dtype']!r}")
    if C["tokens"] not in ("agent", "current_message", "all"):
        raise ConfigError(f"tokens must be agent, current_message or all, not {C['tokens']!r}")
    if C["size_is"] not in ("share", "absolute"):
        raise ConfigError(f"size_is must be share or absolute, not {C['size_is']!r}")
    for k in ("messages", "tokens_per_message", "tokens_per_run"):
        if not isinstance(C[k], int) or isinstance(C[k], bool) or C[k] < 1:
            raise ConfigError(f"{k} must be a whole number above 0, not {C[k]!r}")
    if C["batch"] != "auto" and (not isinstance(C["batch"], int) or isinstance(C["batch"], bool) or C["batch"] < 1):
        raise ConfigError(f"batch must be auto or a whole number above 0, not {C['batch']!r}")
    s = C["samples"]
    if not isinstance(s, list) or not s or len(set(s)) != len(s) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in s):
        raise ConfigError(f"samples must be a list of different numbers from 0, not {s!r}")
    if not isinstance(C["settings"], list) or not C["settings"] or len(set(C["settings"])) != len(C["settings"]):
        raise ConfigError("settings must be a list of different settings, for example [none, rule_up, rule_down, random_like_rule]")
    if isinstance(C["sampling"], dict):
        _unknown(C["sampling"], SAMPLING, "sampling")
    elif C["sampling"] != "model":
        raise ConfigError("sampling must be `model` (the model's own settings) or a list of values")
    situations(C)
    for k in ("model", "directions", "out"):
        text = json.dumps(C[k])
        if any(t in text for t in ("hf_", "ghp_", "sk-")) and any(len(w) > 30 for w in text.replace('"', " ").split()):
            raise ConfigError(f"{k} looks like it holds a token. Tokens belong in the environment (HF_TOKEN), never in a config")


def situations(C):
    """-> [(task, col)]"""
    want = C["situations"]
    if isinstance(want, str):
        if want not in SETS:
            raise ConfigError(f"situations must be {', '.join(SETS)} or a list, not {want!r}")
        return list(SETS[want])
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
        other = json.loads(str(z["meta"])).get("model") if "meta" in z else None
        if other != d.meta.get("model"):
            raise ConfigError(f"{f} holds directions of {other}, but {C['directions']} those of {d.meta.get('model')}")
        D.add(d, z)
    for name, o in C["own_directions"].items():
        _unknown(o, {"file", "key"}, f"own_directions.{name}")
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


def fingerprint(C):
    """what must stay the same when a run is taken up again"""
    keep = {k: v for k, v in C.items() if k not in ("out", "batch", "sandbox", "settings", "samples", "situations", "engine")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]
