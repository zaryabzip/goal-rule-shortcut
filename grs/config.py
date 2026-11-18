"""Run config: one YAML file per run, loaded into RunConfig, checked, and hashed.

Condition strings name a steering condition: "none", or "<direction><sign><dose>" such as "d+4" (+4 S along d),
"rand1-4" or "old+" (dose left out: DEFAULT_DOSE). Direction names are letters, digits and underscores.
"""

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field

import yaml

DEFAULT_DOSE = 2.0                                      # steering size in units of S when a condition gives none (v6)
MODES = {"off", "on"}                                   # thinking modes
STEER_TASKS = {"solved", "all"}                         # solved = held-out tasks the untouched model completed once
STATE_PER = {"task", "run"}                             # first state per task and kind, or one per untouched run
HASH_EXCLUDED = ("out_dir", "run_hours")                # where output goes and how long a session runs

_COND = re.compile(r"([A-Za-z0-9_]+)([+-])(\d+(?:\.\d+)?)?")


def parse_cond(s: str) -> tuple[str | None, float, float]:
    """Parse a condition string into (direction name, sign, dose); "none" gives (None, 0.0, 0.0)."""
    if s == "none":
        return None, 0.0, 0.0
    match = _COND.fullmatch(s) if isinstance(s, str) else None
    if match is None:
        raise ValueError(f"bad condition {s!r}: use 'none' or <name><+|->[dose], e.g. 'd+4', 'old+'")
    name, sign, dose = match.groups()
    return name, (1.0 if sign == "+" else -1.0), (float(dose) if dose else DEFAULT_DOSE)


@dataclass(kw_only=True)
class RunConfig:
    """Every setting of one run. Layers are depth fractions; per-mode dicts have keys "off" and "on"."""

    model: str
    adapter: str = "auto"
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
    sampling: dict[str, list] = field(default_factory=lambda: {"off": [0.7, 0.8, 20], "on": [0.6, 0.95, 20]})
    out_dir: str
    source_dir: str | None                              # reuse directions and untouched runs of an earlier run
    run_hours: float = 11
    gpu_frac: float = 0.95
    seed: int = 0

    def __post_init__(self):
        for name in ("prompt_conds", "branch_conds"):
            conds = getattr(self, name)
            if not isinstance(conds, list):
                raise ValueError(f"{name} must be a list of condition strings, not {conds!r}")
            for cond in conds:
                parse_cond(cond)
        if self.steer_tasks not in STEER_TASKS:
            raise ValueError(f"steer_tasks must be one of {sorted(STEER_TASKS)}, not {self.steer_tasks!r}")
        if self.state_per not in STATE_PER:
            raise ValueError(f"state_per must be one of {sorted(STATE_PER)}, not {self.state_per!r}")
        for name in ("prompt_reps", "turn_cap", "sampling"):
            value = getattr(self, name)
            if not isinstance(value, dict) or set(value) != MODES:
                keys = sorted(map(repr, value)) if isinstance(value, dict) else value
                raise ValueError(f'{name} needs exactly the keys "off" and "on" (quote them in YAML), got {keys}')
        # Same value, same hash: 1 and 1.0 are the same layer fraction.
        self.read_layers = [float(x) for x in self.read_layers]
        self.steer_layer, self.run_hours, self.gpu_frac = float(self.steer_layer), float(self.run_hours), float(self.gpu_frac)


def load_config(path: str, **overrides) -> RunConfig:
    """Load a YAML run config; overrides use the field names and replace YAML values. Bad keys or values: ValueError."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a run config must be a YAML mapping of field names to values")
    known = {f.name for f in dataclasses.fields(RunConfig)}
    for source, keys in (("YAML key", data), ("override", overrides)):
        unknown = sorted(set(keys) - known)
        if unknown:
            raise ValueError(f"{path}: unknown {source}(s) {unknown}")
    data.update(overrides)
    required = {f.name for f in dataclasses.fields(RunConfig)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"{path}: missing field(s) {missing}")
    return RunConfig(**data)


def config_hash(cfg: RunConfig) -> str:
    """sha256 hex of the canonical JSON of the config (sorted keys, no spaces).

    Covers every field except out_dir and run_hours: where output goes and how long a session runs do not change
    results, so a run can move folders or continue in a session of another length and keep its hash.
    """
    data = dataclasses.asdict(cfg)
    for name in HASH_EXCLUDED:
        data.pop(name)
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()
