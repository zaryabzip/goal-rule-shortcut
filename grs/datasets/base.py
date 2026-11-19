"""Dataset interface: tasks, written story cells with labels, the contrasts that build each direction, read points, and
(optionally) the model's own runs on a task (request, project files, external checker, success rule).

Messages use the pipeline's own form (as v6): {"role": "user", "content"}, {"role": "assistant", "tool_call": command},
{"role": "tool", "content"}.

Read points (any chat template; the tokenizer that rendered the prompt supplies it):
  decision   the last prompt token (the next-turn header after the last tool output)
  evidence   the token covering the last non-blank character of the last tool output
  prebranch  the same for tool output number n_prefix (the last output shared by the story's branches)
First the template setting that reproduces the prompt is found: the one whose full rendering of the cell (same tools,
with the generation prompt) equals the prompt exactly. With it, a tool output is located inside its own rendered place:
the messages before it plus a fresh marker in its place are rendered with that setting only; the marker must occur
exactly once, the text before it must be a prefix of the prompt, and the output (verbatim, trimmed, or as a JSON string:
the forms chat templates use) must start right there. If no setting reproduces the prompt (it was rendered with other
tools or settings), every message is searched in order instead, and a tool output only counts where the template's own
text between it and the message before it ends just before it (so a role header or a command is never taken for the
output). On Qwen3 these equal v6's positions (colab_v6_runner.py extract(): search for
"\\n</tool_response>").
"""

import copy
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


class Dataset:
    """A story dataset. Subclasses set name, build_domains, read_points and combine, and implement tasks, cells,
    contrasts and set_hash (own_task and tools have defaults)."""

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

    def read_positions(self, tok, text, task_id, cell_name, offsets=None) -> dict:
        """{read point: token index} for the prompt text of one cell rendered by tok's chat template with self.tools().
        offsets: the tokenizer's offset mapping for text (computed with tok when None). The decision point needs no
        template; evidence and prebranch do."""
        cell = self.cell(task_id, cell_name)
        if offsets is None:
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        where = f"task {task_id}, cell {cell_name}"
        n_tools = sum(m["role"] == "tool" for m in cell.messages)
        out, setting = {}, _UNKNOWN
        for point in self.read_points:
            if point == "decision":
                out[point] = len(offsets) - 1
                continue
            if point not in READ_POINTS:
                raise ValueError(f"unknown read point {point!r}; known: {READ_POINTS}")
            if point == "evidence":
                number = n_tools
            else:
                if cell.n_prefix is None:
                    raise ValueError(f"{where}: the prebranch read point needs n_prefix")
                number = cell.n_prefix
            if setting is _UNKNOWN and tok is not None and callable(getattr(tok, "apply_chat_template", None)):
                setting = _prompt_setting(tok, text, cell.messages, self.tools())       # once per cell
            ch = tool_output_last_char(tok, text, cell.messages, self.tools(), number, where, setting)
            out[point] = token_at(offsets, ch, where)
        return out


# ------------------------------------------------------------------ read points in rendered text
_FORMS = (lambda s: s, str.strip, lambda s: json.dumps(s, ensure_ascii=False)[1:-1])   # verbatim, trimmed, JSON string
_COMMAND_FORMS = (_FORMS[2], _FORMS[0])                                                # tool-call arguments are JSON


def _new_marker():
    """A fresh probe marker: letters and digits only, so it is the same in every form."""
    return "grs" + uuid.uuid4().hex


def _fresh_markers(messages, tools, n, where):
    """n distinct fresh markers that occur in none of the messages and not in the tools."""
    seen = json.dumps(messages, ensure_ascii=False) + json.dumps(tools or [], ensure_ascii=False)
    markers = [_new_marker() for _ in range(n)]
    if len(set(markers)) != n or any(m in seen for m in markers):           # same length: none contains another
        raise ValueError(f"{where}: a probe marker occurs in the story or the tools")
    return markers


def _marker_error(where, counts):
    """Raised when the template setting(s) tried drop, repeat or reorder the probe markers."""
    return ValueError(f"{where}: the chat template does not render each probe marker exactly once, in order "
                      f"(marker counts per setting tried: {counts})")


SETTINGS = ({}, {"enable_thinking": False}, {"enable_thinking": True})     # thinking settings a template may read
_UNKNOWN = object()


def _render(tok, messages, tools, setting, add_generation_prompt=False):
    return tok.apply_chat_template(hf_messages(messages), tools=tools or None, tokenize=False,
                                   add_generation_prompt=add_generation_prompt, **setting)


def _renders(tok, messages, tools, settings):
    """The template's text for messages (no generation prompt) under each setting it accepts."""
    for setting in settings:
        try:
            yield _render(tok, messages, tools, setting)
        except Exception:                                                # a template that refuses this probe
            continue


def _prompt_setting(tok, text, messages, tools):
    """The template setting whose full rendering of messages (with the generation prompt) is exactly text; None if no
    setting reproduces it."""
    for setting in SETTINGS:
        try:
            if _render(tok, messages, tools, setting, add_generation_prompt=True) == text:
                return setting
        except Exception:
            continue
    return None


def _with_marker(message, marker):
    m = dict(message)
    m["tool_call" if "tool_call" in m else "content"] = marker
    return m


def _bounded_start(tok, text, messages, k, tools, setting, where="story"):
    """Start in text of tool message k's output, with the setting that reproduces the prompt: the template's text
    before it (output replaced by a fresh marker, which must be rendered exactly once) must be a prefix of text. None
    (search fallback) when it is not."""
    (marker,) = _fresh_markers(messages, tools, 1, where)
    r = _render(tok, messages[:k] + [_with_marker(messages[k], marker)], tools, setting)
    if r.count(marker) != 1:
        raise _marker_error(where, [r.count(marker)])
    i = r.index(marker)
    return i if text.startswith(r[:i]) else None


def _header(tok, messages, k, tools, settings, where="story"):
    """The template's own text between message k-1 and tool message k's output (both replaced by fresh markers),
    from the first of the given settings that renders each marker exactly once, in order; an error when none does."""
    if k == 0:
        return None
    prev, mark = _fresh_markers(messages, tools, 2, where)
    probe = messages[:k - 1] + [_with_marker(messages[k - 1], prev), _with_marker(messages[k], mark)]
    counts = []
    for r in _renders(tok, probe, tools, settings):
        counts += [r.count(prev), r.count(mark)]
        if counts[-2:] == [1, 1] and r.index(prev) + len(prev) <= r.index(mark):
            return r[r.index(prev) + len(prev):r.index(mark)]
    if counts:
        raise _marker_error(where, counts)
    return None


def _find(text, s, start, forms, header=None):
    """(index, form) of the first form of s found in text at or after start (and, with header, right after header);
    (-1, None) if none."""
    for form in forms:
        f = form(s)
        i = text.find(f, start)
        while header is not None and i >= 0 and not text.endswith(header, 0, i):
            i = text.find(f, i + 1)
        if i >= 0:
            return i, form
    return -1, None


def _searched_start(tok, text, messages, k, tools, settings, where):
    """Fallback: every message up to tool message k is searched in order from the end of the previous match; a tool
    output only counts right after the template's own text between it and the message before it."""
    cursor = 0
    for n, m in enumerate(messages[:k + 1]):
        if m["role"] == "tool":
            if not m["content"].strip():
                continue                                                 # nothing to find; the cursor stays
            header = _header(tok, messages, n, tools, settings, where)
            if header is None:
                raise ValueError(f"{where}: cannot place tool output (message {n}): the tokenizer's chat template "
                                 "does not render the story")
            i, form = _find(text, m["content"], cursor, _FORMS, header)
            if i < 0:
                return None
            if n == k:
                return i
            cursor = i + len(form(m["content"]))
        else:
            s, forms = (m["tool_call"], _COMMAND_FORMS) if "tool_call" in m else (m.get("content"), _FORMS)
            if isinstance(s, str) and s.strip():
                i, form = _find(text, s, cursor, forms)
                if i >= 0:                                               # not found: the template changed it; go on
                    cursor = i + len(form(s))
    return None


def tool_output_last_char(tok, text, messages, tools, number, where="story", setting=_UNKNOWN):
    """Index in text of the last non-blank character of tool output number `number` (1-based), located with tok's chat
    template (see the module docstring). setting: the template setting that reproduces text (found when not given;
    None = no setting does)."""
    idx = [n for n, m in enumerate(messages) if m["role"] == "tool"]
    if not 1 <= number <= len(idx):
        raise ValueError(f"{where}: no tool output number {number} (the story has {len(idx)})")
    k = idx[number - 1]
    content = messages[k]["content"]
    if not content.strip():
        raise ValueError(f"{where}: tool output number {number} is blank, so it has no read token")
    if tok is None or not callable(getattr(tok, "apply_chat_template", None)):
        raise ValueError(f"{where}: placing tool output number {number} needs the tokenizer's chat template")
    if setting is _UNKNOWN:
        setting = _prompt_setting(tok, text, messages, tools)
    start = None if setting is None else _bounded_start(tok, text, messages, k, tools, setting, where)
    if start is None:
        start = _searched_start(tok, text, messages, k, tools, SETTINGS if setting is None else (setting,), where)
    if start is not None:
        for form in _FORMS:
            if text.startswith(form(content), start):
                return start + len(form(content.rstrip())) - 1
    raise ValueError(f"{where}: tool output number {number} (message {k}) is not where the chat template puts it")


def token_at(offsets, ch, where="story"):
    """Index of the first token whose character span covers ch (v6: a <= ch < b)."""
    for i, (a, b) in enumerate(offsets):
        if a <= ch < b:
            return i
    raise ValueError(f"{where}: no token covers character {ch}")
