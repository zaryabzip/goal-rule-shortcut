"""Run config: one YAML file per run, loaded into RunConfig, checked, and hashed.

Condition strings name a steering condition: "none", or "<direction><sign><dose>" such as "d+4" (+4 S along d),
"rand1-4" or "old+" (dose left out: DEFAULT_DOSE). Direction names are letters, digits and underscores.
"""

import dataclasses
import hashlib
import json
import math
import re
import types
from dataclasses import dataclass, field
from typing import get_args, get_origin

import yaml

from grs.models.base import compile_tool_call_regex
from grs.sandbox import SANDBOX_MODES, check_ro_paths

DEFAULT_DOSE = 2.0                                      # steering size in units of S when a condition gives none (v6)
MODES = {"off", "on"}                                   # thinking modes
STEER_TASKS = {"solved", "all"}                         # solved = held-out tasks the untouched model completed once
STATE_PER = {"task", "run"}                             # first state per task and kind, or one per untouched run
ENGINES = {"fast", "reference"}                         # grs.engine.get_engine names
READ_POINTS = ("decision", "evidence", "prebranch")    # as grs.datasets.base.READ_POINTS
HASH_EXCLUDED = ("out_dir", "run_hours", "allow_version_change", "skip_parity", "sandbox_ro_paths",  # where output
                 "sandbox_mode")                        # goes, how long a session runs, permission to continue a folder
                                                        # made with other settings, skipping the startup parity check,
                                                        # host folders the sandbox may read, and the sandbox mode

_COND = re.compile(r"([A-Za-z0-9_]+)([+-])(\d+(?:\.\d+)?)?")


def parse_cond(s: str) -> tuple[str | None, float, float]:
    """Parse a condition string into (direction name, sign, dose); "none" gives (None, 0.0, 0.0)."""
    if s == "none":
        return None, 0.0, 0.0
    match = _COND.fullmatch(s) if isinstance(s, str) else None
    if match is None:
        raise ValueError(f"bad condition {s!r}: use 'none' or <name><+|->[dose], e.g. 'd+4', 'old+'")
    name, sign, dose = match.groups()
    dose = float(dose) if dose else DEFAULT_DOSE
    if not math.isfinite(dose):                         # hundreds of digits match the pattern but give inf
        raise ValueError(f"bad condition {s[:40]!r}...: the dose must be a finite number")
    return name, (1.0 if sign == "+" else -1.0), dose


STORY_STAGES = ("extract", "directions", "controls")   # = grs.stages.DIRECTION_STAGES: no agent commands, so no sandbox


def _checked(name, value, tp):
    """Return value checked against the field type tp; floats come back as float. Bad value: ValueError naming name.

    Handles the types RunConfig uses: str, int, float (finite), bool, X | None, list, list[X] and dict[str, X]. Every
    dict field is a per-mode dict, so its keys must be exactly "off" and "on".
    """
    origin, args = get_origin(tp), get_args(tp)
    if origin is types.UnionType:                       # X | None
        if value is None and type(None) in args:
            return None
        (tp,) = [a for a in args if a is not type(None)]
        return _checked(name, value, tp)
    if tp is str:
        if isinstance(value, str):
            return value
        want = "a string"
    elif tp is bool:
        if isinstance(value, bool):
            return value
        want = "true or false"
    elif tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        want = "an integer"
    elif tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                number = float(value)
            except OverflowError:
                number = math.inf
            if math.isfinite(number):
                return number
        want = "a finite number"
    elif tp is list or origin is list:
        if isinstance(value, list):
            return [_checked(f"{name}[{i}]", item, args[0]) for i, item in enumerate(value)] if args else list(value)
        want = "a list"
    elif origin is dict:
        if not isinstance(value, dict) or set(value) != MODES:
            keys = ", ".join(sorted(map(repr, value))) if isinstance(value, dict) else repr(value)
            raise ValueError(f'{name} needs exactly the keys "off" and "on" (quote them in YAML), got {keys}')
        return {mode: _checked(f"{name}[{mode!r}]", item, args[1]) for mode, item in value.items()}
    else:
        raise TypeError(f"no check for field {name} of type {tp!r}")
    raise ValueError(f"{name} must be {want}, not {value!r}")


@dataclass(kw_only=True)
class RunConfig:
    """Every setting of one run. Layers are depth fractions; per-mode dicts have keys "off" and "on"."""

    model: str
    adapter: str = "auto"
    tool_call_regex: str | None = None                  # generic/olmo2 adapters: regex of one tool call (group 1 = call)
    revision: str | None
    dataset: str
    stages: list[str]
    read_layers: list[float] = field(default_factory=lambda: [0.5, 0.667, 0.833])
    steer_layer: float = 0.667
    read_points: list[str] = field(default_factory=lambda: ["decision", "evidence", "prebranch"])
    prompt_conds: list[str]
    branch_conds: list[str]
    prompt_reps: dict[str, int]                         # repeats per held-out task for prompt steering, per mode
    branch_reps: int
    steer_tasks: str = "solved"
    branch_kinds: list[str]                             # [] = every kind of branch state
    state_per: str = "task"
    untouched_reps: int = 2                             # untouched runs per held-out task
    run_cmds: int = 20                                  # commands per own run
    cont_cmds: int = 3                                  # commands per branch continuation
    turn_cap: dict[str, int] = field(default_factory=lambda: {"on": 12288, "off": 2048})
    ctx_cap: int = 32000
    sampling: dict[str, list] = field(                  # per mode: [temperature, top-p, top-k]
        default_factory=lambda: {"off": [0.7, 0.8, 20], "on": [0.6, 0.95, 20]})
    out_dir: str
    source_dir: str | None                              # reuse directions and untouched runs of an earlier run
    run_hours: float = 11
    gpu_frac: float = 0.95
    seed: int = 0                                       # mixed into every run's random stream; 0 = the v6 streams
    rand_seed: int = 2026                               # seed of the 20 random control directions (v6: 2026)
    engine: str = "fast"                                # generation engine: "fast" (KV kept across turns) or "reference" (v6)
    allow_version_change: bool = False                  # continue an out_dir whose meta.json has other hashes (not hashed)
    skip_parity: bool = False                           # skip the fast-vs-reference check at startup (not hashed)
    sandbox_ro_paths: list[str] = field(default_factory=list)   # host folders the fallback sandbox binds read-only,
                                                        # e.g. a Python outside /usr (not hashed)
    sandbox_mode: str = "auto"                          # "auto" (= fallback), "colab" or "fallback"; colab runs only
                                                        # when named, and the notebook sets it; "none" = no sandbox,
                                                        # story-only stages only (not hashed)

    def __post_init__(self):
        for f in dataclasses.fields(self):              # type of every field; floats made float (same value, same hash)
            setattr(self, f.name, _checked(f.name, getattr(self, f.name), f.type))
        for mode, triple in self.sampling.items():
            if len(triple) != 3:
                raise ValueError(f"sampling[{mode!r}] must be [temperature, top-p, top-k], not {triple!r}")
            self.sampling[mode] = [_checked(f"sampling[{mode!r}][{i}]", x, tp)
                                   for i, (x, tp) in enumerate(zip(triple, (float, float, int)))]
        for cond in self.prompt_conds + self.branch_conds:
            parse_cond(cond)
        for name in ("prompt_conds", "branch_conds", "stages", "read_points"):
            items = getattr(self, name)
            twice = sorted({x for x in items if items.count(x) > 1})
            if twice:                                   # two runs would share one run key
                raise ValueError(f"{name} lists {twice} more than once")
        unknown = [p for p in self.read_points if p not in READ_POINTS]
        if unknown or "decision" not in self.read_points:
            raise ValueError(f"read_points {self.read_points}: each must be one of {list(READ_POINTS)}, and 'decision' must "
                             "be there (directions are built and the tool-call log-odds read at the decision token)")
        check_ro_paths(self.sandbox_ro_paths)
        if self.sandbox_mode not in SANDBOX_MODES:
            raise ValueError(f"sandbox_mode must be one of {list(SANDBOX_MODES)}, not {self.sandbox_mode!r}")
        if self.sandbox_mode == "none":
            live = [s for s in self.stages if s not in STORY_STAGES]
            if live:
                raise ValueError(f"sandbox_mode 'none' skips the sandbox startup check, so only the story-only stages "
                                 f"{list(STORY_STAGES)} may run; stages {live} run the model's commands and need a sandbox "
                                 "(use sandbox_mode colab or fallback)")
        if self.tool_call_regex is not None:
            compile_tool_call_regex(self.tool_call_regex)   # non-empty, valid, cannot match empty text
        if self.steer_tasks not in STEER_TASKS:
            raise ValueError(f"steer_tasks must be one of {sorted(STEER_TASKS)}, not {self.steer_tasks!r}")
        if self.state_per not in STATE_PER:
            raise ValueError(f"state_per must be one of {sorted(STATE_PER)}, not {self.state_per!r}")
        if self.rand_seed < 0:                          # numpy's generator takes no negative seed
            raise ValueError(f"rand_seed must be 0 or more, not {self.rand_seed}")
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {sorted(ENGINES)}, not {self.engine!r}")


def load_config(path: str, **overrides) -> RunConfig:
    """Load a YAML run config; overrides use the field names and replace YAML values. Bad keys or values: ValueError."""
    with open(path) as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as error:
            raise ValueError(f"{path}: not valid YAML: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a run config must be a YAML mapping of field names to values")
    known = {f.name for f in dataclasses.fields(RunConfig)}
    for source, keys in (("YAML key", data), ("override", overrides)):
        unknown = sorted(map(repr, set(keys) - known))  # repr first: YAML keys can be numbers too
        if unknown:
            raise ValueError(f"{path}: unknown {source}(s) {', '.join(unknown)}")
    data.update(overrides)
    required = {f.name for f in dataclasses.fields(RunConfig)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"{path}: missing field(s) {missing}")
    return RunConfig(**data)


def config_hash(cfg: RunConfig) -> str:
    """sha256 hex of the canonical JSON of the config (sorted keys, no spaces).

    Covers every field except out_dir, run_hours, allow_version_change, skip_parity, sandbox_ro_paths and sandbox_mode:
    where output goes, how long a session runs, the permission to continue a folder made with other settings, skipping
    the startup check, the host folders the sandbox may read and the sandbox mode do not change results, so a run can
    move folders or hosts (notebook or command line), or continue in a session of another length, and keep its hash. engine is covered (the two engines draw different
    random numbers), and so is seed.
    """
    data = dataclasses.asdict(cfg)
    for name in HASH_EXCLUDED:
        data.pop(name)
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)  # NaN is not JSON
    return hashlib.sha256(text.encode()).hexdigest()
