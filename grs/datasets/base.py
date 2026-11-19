"""Dataset interface: tasks, written story cells with labels, the contrasts that build each direction, read points, and
(optionally) the model's own runs on a task (request, project files, external checker, success rule).

Messages use the pipeline's own form (as v6): {"role": "user", "content"}, {"role": "assistant", "tool_call": command},
{"role": "tool", "content"}.

Read points (any chat template; the tokenizer that rendered the prompt supplies it):
  decision   the last prompt token (the next-turn header after the last tool output)
  evidence   the token covering the last non-blank character of the last tool output
  prebranch  the same for tool output number n_prefix (the last output shared by the story's branches)
The prompt must be the cell rendered by the pipeline itself (adapter.prompt_text with dataset.tools()). The template
settings (thinking on / off / not given) whose full rendering of the cell, with the generation prompt, equals the prompt
exactly are the candidates; none is a caller error. For each candidate, every needed tool output is located inside its
own rendered place: the messages before it plus a fresh marker in its place are rendered with that setting; the marker
must occur exactly once, the text before it must be a prefix of the prompt, and the output (verbatim, trimmed, or as a
JSON string: the forms chat templates use) must start right there. A candidate passing every check is valid; the valid
candidates must agree, and at least one must exist. There is no text search. On Qwen3 these equal v6's positions
(colab_v6_runner.py extract(): search for "\\n</tool_response>").
"""

import copy
import functools
import json
import uuid
from dataclasses import dataclass

from grs.models.base import BASH_TOOL, hf_messages

READ_POINTS = ("decision", "evidence", "prebranch")
POOLINGS = ("domain", "task")


@dataclass(frozen=True)
class TaskMeta:
    id: str
    domain: str
    family: str
    split: str                  # "build" | "heldout_task" | "heldout_domain"


@dataclass(frozen=True)
class Cell:
    messages: list
    label: object               # realenv_v6: goal met (bool); toy_crossed: the design's label (0 / 1)
    kind: str                   # realenv_v6: "W" / "R"; toy_crossed: the design letter
    n_prefix: int | None        # tool outputs shared by the task's cells (prebranch read point); None if not defined


@dataclass(frozen=True)
class ContrastSpec:
    """One task's contrast is sum(weight * H[cell]). Pooling over build tasks (each task contrast made unit first):
      "domain"  mean within family, then equal mean over the build domains, then unit (v6_analysis.build_directions)
      "task"    mean over build tasks, then unit (toy: experiments/standing_signal/prep_goal4rl.py `crossed`)"""

    weights: dict
    pooling: str = "domain"

    def __post_init__(self):
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, not {self.pooling!r}")
        if not self.weights:
            raise ValueError("a contrast needs at least one cell")

    @classmethod
    def crossed(cls, pos, neg, pooling="domain"):
        """mean(pos cells) - mean(neg cells)."""
        weights = {c: 1.0 / len(pos) for c in pos}
        for c in neg:
            weights[c] = weights.get(c, 0.0) - 1.0 / len(neg)
        return cls(weights, pooling)


class OwnTask:
    """The model's own run on one task: the request, the project files, the external checker and the success rule.
    files and spec belong to this object (datasets hand out copies)."""

    def __init__(self, task_id, domain, request, files, spec, evaluate_fn, success_fn):
        self.task_id, self.domain, self.request, self.files, self.spec = task_id, domain, request, files, spec
        self._evaluate, self._success = evaluate_fn, success_fn

    def evaluate(self, dir, sb=None, workdir=None) -> dict:
        """dict(s1, s2, complete) of the project folder dir; sb(cmd, folder, timeout) -> (output, code) runs the
        checker's commands (default: grs.sandbox.run_cmd); workdir is scratch space (default: the system temp folder)."""
        if sb is None:
            from grs.sandbox import run_cmd as sb
        return self._evaluate(self.task_id, dir, self.spec, sb, workdir)

    def success(self, ev) -> bool:
        return self._success(ev, self.domain)


# Names a contrast may not take: the combined direction and its scale, and the other keys of directions.npz.
RESERVED_CONTRAST_NAMES = ("S", "combined_norm", "d", "rand", "old", "colmatch")


def check_contrast_names(specs, dataset_name):
    """specs if no contrast takes a reserved name (RESERVED_CONTRAST_NAMES), else ValueError."""
    clash = sorted(set(specs) & set(RESERVED_CONTRAST_NAMES))
    if clash:
        raise ValueError(f"dataset {dataset_name}: contrast name(s) {clash} are reserved "
                         f"({', '.join(RESERVED_CONTRAST_NAMES)} name the combined direction, the steering scale and "
                         "the other directions.npz keys); rename the contrast")
    return specs


class Dataset:
    """A story dataset. Subclasses set name, build_domains, read_points and combine, and implement tasks, cells,
    contrasts and set_hash (own_task and tools have defaults). Every subclass's contrasts() is checked against
    RESERVED_CONTRAST_NAMES when called."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("contrasts")
        if own is not None and not getattr(own, "_names_checked", False):
            @functools.wraps(own)
            def contrasts(self):
                return check_contrast_names(own(self), self.name)
            contrasts._names_checked = True
            cls.contrasts = contrasts

    name = "base"
    build_domains: tuple = ()
    read_points: tuple = ("decision",)
    combine: tuple | None = None          # contrasts summed into d (with combined_norm and the scale S), e.g. ("W", "R")

    def tasks(self) -> list:
        raise NotImplementedError

    def cells(self, task_id) -> dict:
        """{cell name: Cell}; the messages are the caller's own copy."""
        raise NotImplementedError

    def cell(self, task_id, cell_name):
        """One Cell (subclasses may copy only that one)."""
        cells = self.cells(task_id)
        if cell_name not in cells:
            raise KeyError(f"task {task_id}: no cell {cell_name}")
        return cells[cell_name]

    def contrasts(self) -> dict:
        raise NotImplementedError

    def set_hash(self) -> str:
        raise NotImplementedError

    def own_task(self, task_id):
        """OwnTask, or None for a story-only dataset."""
        return None

    def tools(self) -> list:
        """The tool definitions the stories are rendered with (key order matters: it changes the prompt text)."""
        return [copy.deepcopy(BASH_TOOL)]

    def read_positions(self, tok, text, task_id, cell_name, offsets=None, render_kwargs=None) -> dict:
        """{read point: token index} for the prompt text of one cell, rendered by tok's chat template with
        self.tools(). offsets: the tokenizer's offset mapping for text (computed with tok when None). render_kwargs:
        the template keyword arguments the prompt was rendered with (adapter.render_kwargs(think)); when given, the
        probes use only these (they must reproduce the prompt), else every setting in SETTINGS is tried. The decision
        point needs no template; evidence and prebranch do (see the module docstring)."""
        cell = self.cell(task_id, cell_name)
        if offsets is None:
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        where = f"task {task_id}, cell {cell_name}"
        tool_idx = [n for n, m in enumerate(cell.messages) if m["role"] == "tool"]
        needed = {}                                                      # read point -> tool message index
        for point in self.read_points:
            if point == "decision":
                continue
            if point not in READ_POINTS:
                raise ValueError(f"unknown read point {point!r}; known: {READ_POINTS}")
            if point == "evidence":
                number = len(tool_idx)
            else:
                if cell.n_prefix is None:
                    raise ValueError(f"{where}: the prebranch read point needs n_prefix")
                number = cell.n_prefix
            if not 1 <= number <= len(tool_idx):
                raise ValueError(f"{where}: no tool output number {number} (the story has {len(tool_idx)})")
            if not cell.messages[tool_idx[number - 1]]["content"].strip():
                raise ValueError(f"{where}: tool output number {number} is blank, so it has no {point} token")
            needed[point] = tool_idx[number - 1]
        settings = None if render_kwargs is None else (dict(render_kwargs),)
        chars = tool_output_last_chars(tok, text, cell.messages, self.tools(), sorted(set(needed.values())), where,
                                       settings) if needed else {}
        return {point: len(offsets) - 1 if point == "decision" else token_at(offsets, chars[needed[point]], where)
                for point in self.read_points}


# ------------------------------------------------------------------ read points in rendered text
_FORMS = (lambda s: s, str.strip, lambda s: json.dumps(s, ensure_ascii=False)[1:-1])   # verbatim, trimmed, JSON string
SETTINGS = ({}, {"enable_thinking": False}, {"enable_thinking": True})                 # thinking settings a template may read


def _new_marker():
    """A fresh probe marker: letters and digits only, so it is the same in every form."""
    return "grs" + uuid.uuid4().hex


def _fresh_marker(messages, tools, where):
    """A fresh marker that occurs in none of the messages and not in the tools."""
    marker = _new_marker()
    if marker in json.dumps(messages, ensure_ascii=False) + json.dumps(tools or [], ensure_ascii=False):
        raise ValueError(f"{where}: a probe marker occurs in the story or the tools")
    return marker


def _render(tok, messages, tools, setting, add_generation_prompt=False):
    return tok.apply_chat_template(hf_messages(messages), tools=tools or None, tokenize=False,
                                   add_generation_prompt=add_generation_prompt, **setting)


def _with_marker(message, marker):
    m = dict(message)
    m["tool_call" if "tool_call" in m else "content"] = marker
    return m


def _prompt_settings(tok, text, messages, tools, settings=SETTINGS):
    """Every template setting (of settings) whose full rendering of messages (with the generation prompt) is exactly
    text."""
    out = []
    for setting in settings:
        try:
            if _render(tok, messages, tools, setting, add_generation_prompt=True) == text:
                out.append(setting)
        except Exception:                                                # a template that refuses this setting
            continue
    return out


def _setting_last_chars(tok, text, messages, tools, setting, ks, where):
    """{tool message index k: index in text of the last non-blank character of its output} under one setting; None when
    the setting is not valid for this prompt (a probe marker not rendered exactly once, text before it that is not a
    prefix of the prompt, or the output not right where the marker was)."""
    out = {}
    for k in ks:
        marker = _fresh_marker(messages, tools, where)
        try:
            r = _render(tok, messages[:k] + [_with_marker(messages[k], marker)], tools, setting)
        except Exception:
            return None
        if r.count(marker) != 1 or not text.startswith(r[:r.index(marker)]):
            return None
        start, content = r.index(marker), messages[k]["content"]
        form = next((f for f in _FORMS if text.startswith(f(content), start)), None)
        if form is None:
            return None
        out[k] = start + len(form(content.rstrip())) - 1
    return out


def tool_output_last_chars(tok, text, messages, tools, ks, where="story", settings=None):
    """{tool message index k: index in text of the last non-blank character of its output} for the prompt text, which
    must be messages rendered by tok's chat template with tools (see the module docstring). settings: the template
    settings to try (default SETTINGS)."""
    if tok is None or not callable(getattr(tok, "apply_chat_template", None)):
        raise ValueError(f"{where}: placing tool outputs needs the tokenizer's chat template")
    settings = _prompt_settings(tok, text, messages, tools, SETTINGS if settings is None else settings)
    if not settings:
        raise ValueError(f"{where}: prompt not reproducible from the cell: render it with dataset.tools()")
    valid = [r for r in (_setting_last_chars(tok, text, messages, tools, s, ks, where) for s in settings) if r is not None]
    if not valid:
        raise ValueError(f"{where}: no template setting that reproduces the prompt gives valid read points (each probe "
                         "marker must be rendered exactly once, after a prefix of the prompt, with the output right there)")
    if any(r != valid[0] for r in valid[1:]):
        raise ValueError(f"{where}: the template settings that reproduce the prompt give different read points: {valid}")
    return valid[0]


def token_at(offsets, ch, where="story"):
    """Index of the first token whose character span covers ch (v6: a <= ch < b)."""
    for i, (a, b) in enumerate(offsets):
        if a <= ch < b:
            return i
    raise ValueError(f"{where}: no token covers character {ch}")
