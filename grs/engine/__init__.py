"""Generation engines: one model, many agent runs, steering by a hook on one decoder layer.

get_engine("reference") is the v6 engine (colab_v6_runner.py) behind the Engine interface: every chunk re-reads each
run's whole token history. get_engine("fast") keeps each run's KV cache across turns and batch changes and reads only
new tokens. Both: load(cfg), forward_read(seqs, positions), step(runs, waiting=0), extend(run, token_ids), release(run).

A run is a RunState (v6 new_run's fields). The engine appends a turn's tokens to run.partial; the stage code parses the
turn, runs its commands, and calls engine.extend(run, tool_result_ids): partial moves into ids, then the ids follow.
A run must be passed to step() only when it has unread tokens: a new run, a run after extend(), or a run whose turn
was cut short (step returned it unfinished).
"""

from dataclasses import dataclass, field, fields
from typing import Any

MODES = ("off", "on")
TRANSIENT = ("gstate", "kv")                            # engine state: never saved, copied with the run, or compared


@dataclass(eq=False)
class RunState:
    """One agent run (v6 new_run). think is the v6 mode string "off" / "on": v6 seeds and sampling are keyed on it."""

    key: str
    pair: str                                           # paired draws: runs of one pair share their random numbers
    task: str
    think: str
    mode: str = ""
    cond: str = "none"
    vec: list | None = None                             # steering vector (sign * dose * S * unit direction), or None
    ids: list = field(default_factory=list)             # tokens before the current turn
    p0: int = 0                                         # steering acts at absolute positions >= p0
    n_prompt: int = -1                                  # -1: len(ids) at creation
    dir: str | None = None
    snap0: Any = None
    turns: list = field(default_factory=list)
    partial: list = field(default_factory=list)         # tokens of the current turn
    gstate: Any = None                                  # reference engine: the run's generator state within a turn
    n_cmd: int = 0
    n_gen: int = 0
    cmd_cap: int = 0
    tok_cap: int = 0
    turn_cap: int = 0
    stop: str | None = None
    evals: list = field(default_factory=list)
    state: Any = None
    kv: Any = field(default=None, repr=False)           # fast engine: the run's cache handle

    def __post_init__(self):
        if self.think not in MODES:
            raise ValueError(f"think must be 'off' or 'on' (the v6 mode string), not {self.think!r}")
        if self.n_prompt < 0:
            self.n_prompt = len(self.ids)

    def to_dict(self) -> dict:
        """The run's fields without engine state (gstate, kv); values are not copied."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name not in TRANSIENT}


def new_run(key, pair, tid, think, mode, cond, vec, ids, p0, snap0, cmd_cap, tok_cap, state=None) -> RunState:
    """v6 new_run: a run before its first turn."""
    return RunState(key=key, pair=pair, task=tid, think=think, mode=mode, cond=cond,
                    vec=None if vec is None else [float(x) for x in vec], ids=list(ids), p0=p0, snap0=snap0,
                    cmd_cap=cmd_cap, tok_cap=tok_cap, state=state)


def get_engine(name: str):
    """A new, unloaded engine: "fast" or "reference". Call load(cfg) (or setup(model, ...)) before use."""
    if name == "fast":
        from .hf_fast import FastEngine
        return FastEngine()
    if name == "reference":
        from .hf_reference import ReferenceEngine
        return ReferenceEngine()
    raise ValueError(f"unknown engine {name!r}: use 'fast' or 'reference'")


__all__ = ["RunState", "new_run", "get_engine"]
