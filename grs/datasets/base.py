"""Dataset interface: tasks, written story cells with labels, the contrasts that build each direction, read points, and
(optionally) the model's own runs on a task (request, project files, external checker, success rule).

Messages use the pipeline's own form (as v6): {"role": "user", "content"}, {"role": "assistant", "tool_call": command},
{"role": "tool", "content"}.

Read points are found without knowing the chat template: each message's text is searched in the rendered prompt in
message order (verbatim, stripped, or as a JSON string, the forms chat templates use), so a tool output is found after
the command that produced it.
  decision   the last prompt token (the next-turn header after the last tool output)
  evidence   the token covering the last non-blank character of the last tool output
  prebranch  the same for tool output number n_prefix (the last output shared by the story's branches)
On Qwen3 these equal v6's positions (colab_v6_runner.py extract(): search for "\\n</tool_response>").
"""

import json
from dataclasses import dataclass

from grs.models.base import BASH_TOOL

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
    """The model's own run on one task: the request, the project files, the external checker and the success rule."""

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
        raise NotImplementedError

    def contrasts(self) -> dict:
        raise NotImplementedError

    def set_hash(self) -> str:
        raise NotImplementedError

    def own_task(self, task_id):
        """OwnTask, or None for a story-only dataset."""
        return None

    def tools(self) -> list:
        """The tool definitions the stories are rendered with (key order matters: it changes the prompt text)."""
        return [BASH_TOOL]

    def read_positions(self, tok, text, task_id, cell_name, offsets=None) -> dict:
        """{read point: token index} for the rendered prompt text of one cell. offsets: the tokenizer's offset mapping
        for text (computed with tok when None)."""
        cells = self.cells(task_id)
        if cell_name not in cells:
            raise KeyError(f"task {task_id}: no cell {cell_name}")
        cell = cells[cell_name]
        if offsets is None:
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        where = f"task {task_id}, cell {cell_name}"
        out, last_chars = {}, None
        for point in self.read_points:
            if point == "decision":
                out[point] = len(offsets) - 1
                continue
            if point not in READ_POINTS:
                raise ValueError(f"unknown read point {point!r}; known: {READ_POINTS}")
            if last_chars is None:
                last_chars = tool_output_last_chars(text, cell.messages, where)
            if point == "evidence":
                k = len(last_chars)
            else:
                if cell.n_prefix is None:
                    raise ValueError(f"{where}: the prebranch read point needs n_prefix")
                k = cell.n_prefix
            if not 1 <= k <= len(last_chars):
                raise ValueError(f"{where}: no tool output number {k} (the story has {len(last_chars)})")
            if last_chars[k - 1] is None:
                raise ValueError(f"{where}: tool output number {k} is blank, so it has no {point} token")
            out[point] = token_at(offsets, last_chars[k - 1], where)
        return out


# ------------------------------------------------------------------ read points in rendered text
_FORMS = (lambda s: s, str.strip, lambda s: json.dumps(s, ensure_ascii=False)[1:-1])   # verbatim, trimmed, JSON string
_COMMAND_FORMS = (_FORMS[2], _FORMS[0])                                                # tool-call arguments are JSON


def _find(text, s, start, forms):
    """(start index, form) of the first form of s found in text at or after start; (-1, None) if none."""
    for form in forms:
        i = text.find(form(s), start)
        if i >= 0:
            return i, form
    return -1, None


def tool_output_last_chars(text, messages, where="story"):
    """For each tool message in order: the index in text of the last non-blank character of its output (None for a
    blank output). Every message is searched for in order, from the end of the previous match."""
    cursor, out = 0, []
    for n, m in enumerate(messages):
        if m["role"] == "tool":
            content = m["content"]
            if not content.strip():
                out.append(None)                                        # nothing to find; the cursor stays
                continue
            i, form = _find(text, content, cursor, _FORMS)
            if i < 0:
                raise ValueError(f"{where}: tool output number {len(out) + 1} (message {n}) is not in the prompt text")
            out.append(i + len(form(content.rstrip())) - 1)
            cursor = i + len(form(content))
        else:
            s, forms = (m["tool_call"], _COMMAND_FORMS) if "tool_call" in m else (m.get("content"), _FORMS)
            if isinstance(s, str) and s.strip():
                i, form = _find(text, s, cursor, forms)
                if i >= 0:                                              # not found: the template changed it; go on
                    cursor = i + len(form(s))
    return out


def token_at(offsets, ch, where="story"):
    """Index of the first token whose character span covers ch (v6: a <= ch < b)."""
    for i, (a, b) in enumerate(offsets):
        if a <= ch < b:
            return i
    raise ValueError(f"{where}: no token covers character {ch}")
