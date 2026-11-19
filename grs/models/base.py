"""Model adapter base: how one chat model family writes prompts, tool calls, tool results and turn ends.

The engine keeps append-only token sequences (KV cache kept): it appends the raw generated tokens of a turn, then
tool_result_text(outputs, think). So tool_result_text starts right after the turn-end token the model generated, and
ends with next_turn_header(think).

An adapter learns its facts from the tokenizer's chat template, so it must be bound to the tokenizer once: bind(tok).
Methods that take tok bind on their own; tool_result_text, next_turn_header and parse_turn (except llama3's) raise
RuntimeError until then. supports_thinking and emits_thinking give the family default before bind (MiMo: no switch,
emits thinking; other Qwen3 models: switch).

Template keyword arguments: enable_thinking when the template has the switch, and reasoning_effort="medium" when the
template reads reasoning_effort (Qwen3.8 adds a "Reasoning effort is set to xhigh" system line otherwise; medium adds
no text, so the prompt keeps no system text of the pipeline's own).

Messages use the pipeline's own form (as v6): {"role": "user", "content"}, {"role": "assistant", "tool_call": command}
and {"role": "tool", "content"}; assistant messages without "tool_call" pass through unchanged (Hugging Face form).
"""

import ast
import dataclasses
import json
import re
import warnings

# The v6 bash tool. Same content as realenv/env.py BASH_TOOL, but in the key order of the v6 data the v6 runs sent to
# the model (sorted keys). The order is load-bearing: the chat template's tojson keeps key order, so another order
# gives another prompt text and other tokens.
BASH_TOOL = {
    "function": {
        "description": "Run a shell command in the project directory and return its output.",
        "name": "bash",
        "parameters": {
            "properties": {"command": {"description": "The command to run.", "type": "string"}},
            "required": ["command"],
            "type": "object",
        },
    },
    "type": "function",
}

TC_FULL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)    # v6: one complete <tool_call> block
FC_OPEN, FC_CLOSE = "<function_calls>", "</function_calls>"           # OLMo 3: a block of pythonic calls
PYTHON_TAG = "<|python_tag|>"                                         # Llama 3.1: a tool call follows
_XML_FUNCTION = re.compile(r"<function=([^>\n]*)>(.*)</function>", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([^>\n]*)>(.*?)</parameter>", re.S)
LAYER_PATHS = ("model.layers", "model.language_model.layers", "language_model.layers")   # under the loaded model

# Probe strings for rendering short conversations through a chat template.
PROBE_USER = "grs-probe-user-5d1e"
PROBE_CMD = "grs-probe-command-5d1e"
PROBE_OUT = "grs-probe-output-5d1e"
PROBE_REPLY = "grs-probe-reply-5d1e"


def bash_call(command: str) -> dict:
    """One bash tool call in Hugging Face form (v6 hf())."""
    return {"type": "function", "function": {"name": "bash", "arguments": {"command": command}}}


def hf_messages(messages: list[dict]) -> list[dict]:
    """Pipeline messages to Hugging Face chat messages; equals v6 hf() on v6 messages."""
    out = []
    for m in messages:
        role = m["role"]
        if role == "assistant" and "tool_call" in m:
            out.append({"role": "assistant", "content": "", "tool_calls": [bash_call(m["tool_call"])]})
        elif role == "assistant":
            out.append(dict(m))
        elif role in ("user", "tool", "system"):
            out.append({"role": role, "content": m["content"]})
        else:
            raise ValueError(f"unknown message role {role!r}")
    return out


def resolve_layer(frac: float, n_layers: int) -> int:
    """Layer index for a depth fraction: round(frac * n_layers), e.g. 0.667 of 36 layers is 24."""
    if not 0 <= frac <= 1:
        raise ValueError(f"layer fraction must be between 0 and 1, not {frac!r}")
    return round(frac * n_layers)


def compile_tool_call_regex(pattern):
    """The compiled tool_call_regex; ValueError if it is not a non-empty valid regex that cannot match empty text."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"tool_call_regex must be a non-empty string, not {pattern!r}")
    try:
        rx = re.compile(pattern, re.S)
    except re.error as error:
        raise ValueError(f"tool_call_regex is not a valid regex: {error}") from error
    if rx.search("") is not None:
        raise ValueError(f"tool_call_regex {pattern!r} matches empty text (it would find a call everywhere)")
    return rx


def template_text(tok):
    """The tokenizer's chat template source ("" if none; named templates joined)."""
    template = getattr(tok, "chat_template", None)
    if isinstance(template, dict):
        return "\n".join(str(t) for t in template.values())
    return template if isinstance(template, str) else ""


def render(tok, messages, tools, add_generation_prompt, template_kwargs):
    """The chat template's text for messages (never tokenized)."""
    return tok.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                   add_generation_prompt=add_generation_prompt, **template_kwargs)


def single_token_id(tok, text):
    """The id of text if the tokenizer encodes it as exactly one token, else None."""
    ids = tok.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def special_strings(tok):
    """Added and special token strings of the tokenizer."""
    names = set(tok.get_added_vocab()) if hasattr(tok, "get_added_vocab") else set()
    names.update(getattr(tok, "all_special_tokens", []) or [])
    return names


def check_think(think):
    """think is a mode flag: True or False (v6 wrote "on"/"off", and bool("off") is True)."""
    if not isinstance(think, bool):
        raise TypeError(f"think must be True or False, not {think!r}")
    return think


def answer_part(text, think):
    """v6: the text after the last </think>; with thinking on and no </think> yet, nothing."""
    return text.split("</think>")[-1] if (not think or "</think>" in text) else ""


def parse_json_call(body, argument_keys=("arguments",)):
    """The command of a JSON bash call ({"name": "bash", "arguments": {"command": ...}}), else None (v6 rules)."""
    try:
        call = json.loads(body)
        if call.get("name") != "bash":
            return None
        key = next(k for k in argument_keys if k in call)
        return str(call[key]["command"])
    except Exception:                                   # v6 counted any failure as a malformed call
        return None


def parse_xml_call(body):
    """The command of an XML bash call (<function=bash><parameter=command>...</parameter></function>), else None.

    One newline on each side of a parameter value belongs to the format and is removed; nothing else is stripped.
    """
    match = _XML_FUNCTION.fullmatch(body)
    if match is None or match.group(1) != "bash" or _XML_PARAMETER.sub("", match.group(2)).strip():
        return None
    params = {}
    for p in _XML_PARAMETER.finditer(match.group(2)):
        value = p.group(2)
        value = value[1:] if value.startswith("\n") else value
        params[p.group(1)] = value[:-1] if value.endswith("\n") else value
    return params.get("command")


def parse_call_body(body):
    """The command in a call body of unknown format (tool_call_regex): XML if it starts with <function=, else JSON."""
    return parse_xml_call(body) if body.startswith("<function=") else parse_json_call(body)


BODY_PARSERS = {"qwen_json": parse_json_call, "qwen_xml": parse_xml_call}


def parse_tagged_calls(ans, parse_body):
    """v6 parse of <tool_call> blocks: malformed when a block is not closed or a body does not parse."""
    calls, malformed = [], ans.count("<tool_call>") != len(TC_FULL.findall(ans))
    for m in TC_FULL.finditer(ans):
        command = parse_body(m.group(1))
        calls.append(command)
        malformed = malformed or command is None
    return calls, malformed


def pythonic_command(node):
    """The command of one parsed statement if it is exactly bash(command="<string literal>"), else None."""
    call = node.value if isinstance(node, ast.Expr) else None
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "bash"
            and not call.args and len(call.keywords) == 1 and call.keywords[0].arg == "command"):
        return None
    value = call.keywords[0].value
    return value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None


def parse_pythonic_block(body):
    """The commands of one closed <function_calls> block, parsed with ast as a module: one entry per statement, None
    for a statement that is not bash(command="<string literal>"); [None] if the block does not parse or is empty."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")             # e.g. invalid escape sequences in a string
            statements = ast.parse(body.strip()).body
    except Exception:                                   # SyntaxError, ValueError (null bytes), RecursionError
        return [None]
    return [pythonic_command(node) for node in statements] or [None]


def parse_llama_json(body, ended):
    """A Llama-style turn: the whole reply is one JSON call (optionally after <|python_tag|>); else a plain reply."""
    opened = PYTHON_TAG in body
    body = body.split(PYTHON_TAG, 1)[1] if opened else body
    body = body.strip()
    if not (opened or body.startswith("{")):
        return [], False
    if not ended:
        return [], True                                 # the call was cut by the token cap
    command = parse_json_call(body, ("parameters", "arguments"))
    return [command], command is None


def strip_end(text, end_strings):
    """(text without its trailing turn-end token, whether it had one)."""
    for s in end_strings:
        if text.endswith(s):
            return text[:-len(s)], True
    return text, False


# ------------------------------------------------------------------ the shared turn scanner
# Call blocks per tool-call format: (opening marker, closing marker, how strings are written inside the block).
CALL_BLOCKS = {"qwen_json": ("<tool_call>", "</tool_call>", "json"), "qwen_xml": ("<tool_call>", "</tool_call>", "xml"),
               "pythonic": (FC_OPEN, FC_CLOSE, "python")}
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
_XML_PARAM_OPEN = re.compile(r"<parameter=[^>\n]*>")


@dataclasses.dataclass
class Scan:
    """What scan_turn found in one generated turn."""

    answer: tuple[int, int]                             # the answer span (start, end) in the text
    blocks: list[tuple[str, bool]]                      # call blocks in the answer: (raw body, closed)
    ended_in_thinking: bool                             # the text ends inside a thinking block
    unclosed_call_block: bool                           # a call block in the answer has no closing marker


def _skip_string(text, i, strings):
    """Index just after the string literal that starts at text[i] (json: "..."; python: '...', "...", triple quotes).

    Backslash escapes the next character. A one-line string that meets a newline ends there (resync after a stray
    quote; such a string is invalid anyway)."""
    n = len(text)
    quote = text[i]
    if strings == "python" and text.startswith(quote * 3, i):
        j = i + 3
        while j < n:
            if text[j] == "\\":
                j += 2
            elif text.startswith(quote * 3, j):
                return j + 3
            else:
                j += 1
        return n
    j = i + 1
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
        elif c == quote:
            return j + 1
        elif c == "\n":
            return j
        else:
            j += 1
    return n


def _scan_call_body(text, i, close, strings):
    """Walk a call block body from text[i], string-aware for its format.

    Returns (body end, next index, status): status "closed" (the closing marker, outside strings, ends the block),
    "abandoned" (a <think> or </think> outside strings: not a real call block; scanning resumes at that tag) or
    "unclosed" (the text ended first)."""
    n = len(text)
    j = i
    while j < n:
        if close and text.startswith(close, j):
            return j, j + len(close), "closed"
        if text.startswith(THINK_OPEN, j) or text.startswith(THINK_CLOSE, j):
            return j, j, "abandoned"
        c = text[j]
        if strings == "xml":
            m = _XML_PARAM_OPEN.match(text, j)
            if m:                                       # a parameter body is raw text up to </parameter>
                end = text.find("</parameter>", m.end())
                j = n if end < 0 else end + len("</parameter>")
                continue
        elif c == '"' or (strings == "python" and c == "'"):
            j = _skip_string(text, j, strings)
            continue
        j += 1
    return n, n, "unclosed"


def scan_turn(text, fmt, starts_in_thinking=False):
    """Walk a generated turn once, keeping a state: answer, thinking, or inside a call block.

    Thinking: <think> opens it, </think> closes it; the answer is the text after the last </think> (a </think> in the
    answer state closes thinking that the turn header opened). Call blocks (CALL_BLOCKS[fmt]) are read string-aware
    (JSON strings, XML parameter bodies, Python string literals), so markers or thinking tags quoted inside a command
    never change the state. A llama_json reply that starts the answer with "{" or <|python_tag|> is one JSON block to
    the end of the text. Call blocks inside thinking are skipped the same way but are not answer.
    """
    spec = CALL_BLOCKS.get(fmt)
    n = len(text)
    state = "thinking" if starts_in_thinking else "answer"
    answer_start, think_open = 0, (0 if starts_in_thinking else None)
    blocks = []                                         # (open position, body start, body end, closed, parent state)
    i = 0

    def llama_reply(at):
        """Index after a llama_json reply that starts at the answer start, or None if the answer is not one."""
        k = at + len(text[at:]) - len(text[at:].lstrip())
        if fmt != "llama_json" or not text.startswith(("{", PYTHON_TAG), k):
            return None
        body_start = k + (len(PYTHON_TAG) if text.startswith(PYTHON_TAG, k) else 0)
        return _scan_call_body(text, body_start, None, "json")[1]

    if state == "answer":
        i = llama_reply(0) or 0
    while i < n:
        tags = [THINK_OPEN, THINK_CLOSE] + ([spec[0]] if spec else [])
        hits = [(text.find(t, i), t) for t in tags]
        hits = [(p, t) for p, t in hits if p >= 0]
        if not hits:
            break
        p, tag = min(hits)
        if tag == THINK_OPEN:
            if state == "answer":
                state, think_open = "thinking", p
            i = p + len(tag)
        elif tag == THINK_CLOSE:
            state, answer_start, think_open = "answer", p + len(tag), None
            i = llama_reply(answer_start) or answer_start
        else:
            body_start = p + len(tag)
            end, i, status = _scan_call_body(text, body_start, spec[1], spec[2])
            blocks.append((p, body_start, end, status == "closed", state))
    if state == "thinking":
        lo, hi = answer_start, think_open
    else:
        lo, hi = answer_start, n
    answer_blocks = [(text[b:e], closed) for p, b, e, closed, parent in blocks if parent == "answer" and lo <= p < hi]
    return Scan((lo, hi), answer_blocks, state == "thinking", any(not closed for _, closed in answer_blocks))


def parse_scanned(text, fmt, ended, starts_in_thinking=False, regex=None):
    """(commands, malformed) of a turn read with scan_turn; text has no trailing turn-end token.

    Closed blocks are parsed by format (JSON, XML, or a Python module for OLMo 3, each block on its own). An unclosed
    block makes the turn malformed (OLMo 3 also adds a None call for it). A turn that ended inside thinking is
    malformed. llama_json and tool_call_regex read the answer text."""
    scan = scan_turn(text, fmt, starts_in_thinking)
    answer = text[scan.answer[0]:scan.answer[1]]
    if fmt == "regex":
        group = "call" if "call" in regex.groupindex else (1 if regex.groups else 0)
        bodies = [m.group(group) for m in regex.finditer(answer)]
        calls = [None if body is None else parse_call_body(body.strip()) for body in bodies]
        malformed = None in calls
    elif fmt == "llama_json":
        calls, malformed = parse_llama_json(answer, ended)
    else:
        calls = []
        for body, closed in scan.blocks:
            if closed and fmt == "pythonic":
                calls += parse_pythonic_block(body)
            elif closed:
                calls.append(BODY_PARSERS[fmt](body.strip()))
            elif fmt == "pythonic":
                calls.append(None)                      # OLMo 3: an unclosed block is a malformed call
        malformed = None in calls or scan.unclosed_call_block
    return calls, malformed or (ended and scan.ended_in_thinking)


def detect_tool_format(text):
    """How a rendered probe conversation writes the assistant's bash call: qwen_json, qwen_xml, llama_json, pythonic
    or None.

    text is [user PROBE_USER, assistant calling bash with PROBE_CMD, tool PROBE_OUT]; only the part between the user
    message and the tool output is read (tool definitions in the system or user turn would mislead).
    """
    start = text.find(PROBE_USER)
    end = text.find(PROBE_OUT, start + 1)
    seg = text[start + len(PROBE_USER):end if end >= 0 else len(text)]
    if PROBE_CMD not in seg:
        return None
    if "<function=bash>" in seg and "<parameter=command>" in seg:
        return "qwen_xml"
    if re.search(r'<tool_call>\s*\{"name": "bash"', seg):
        return "qwen_json"
    if re.search(r'\{"name": "bash", "parameters": ', seg):
        return "llama_json"
    if FC_OPEN in seg and re.search(r"\bbash\(command=", seg):
        return "pythonic"
    return None


class ModelAdapter:
    """Prompts, tool-call parsing, tool results and turn ends for one chat model family."""

    name = "base"
    default_thinking = False                            # supports_thinking before bind (the family default)
    default_emits = False                               # emits_thinking before bind

    def __init__(self, tool_call_regex: str | None = None):
        self._tok = None
        self._header = {}
        self._extra = {}                                # template keyword arguments besides enable_thinking
        self._thinking = False
        self._emits = False
        self.tool_format = None                         # qwen_json, qwen_xml, llama_json, pythonic or "regex"
        self.tool_call_regex = None if tool_call_regex is None else compile_tool_call_regex(tool_call_regex)

    # ---------------------------------------------------------------- binding
    def bind(self, tok):
        """Learn the template's facts from tok (once per tokenizer); returns self."""
        if tok is not self._tok:
            self._tok, self._header = None, {}
            self._learn(tok)
            self._tok = tok
        return self

    def _learn(self, tok):
        """Check the template uses tools and find its tool-call format; family adapters add their own checks."""
        self._extra = {"reasoning_effort": "medium"} if "reasoning_effort" in template_text(tok) else {}
        with_tools = render(tok, [{"role": "user", "content": PROBE_USER}], [BASH_TOOL], True, self._extra)
        without = render(tok, [{"role": "user", "content": PROBE_USER}], None, True, self._extra)
        if with_tools == without or "bash" not in with_tools:
            raise ValueError("chat template ignores tools")
        probe = [{"role": "user", "content": PROBE_USER}, {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)]},
                 {"role": "tool", "content": PROBE_OUT}]
        self.tool_format = detect_tool_format(render(tok, probe, [BASH_TOOL], False, self._extra))

    def _bound_tok(self):
        if self._tok is None:
            raise RuntimeError(f"{self.name} adapter: bind it to its tokenizer first (adapter.bind(tok) or prompt_text)")
        return self._tok

    @property
    def supports_thinking(self) -> bool:
        """True when the chat template takes enable_thinking; the family default before bind."""
        return self._thinking if self._tok is not None else self.default_thinking

    @property
    def emits_thinking(self) -> bool:
        """True when the model writes <think> blocks with no template switch (MiMo); the family default before bind."""
        return self._emits if self._tok is not None else self.default_emits

    def _template_kwargs(self, think):
        if check_think(think) and not self.supports_thinking:
            raise ValueError(f"{self.name} adapter: this chat template has no thinking switch (enable_thinking); "
                             "use think=False")
        return {**self._extra, **({"enable_thinking": think} if self.supports_thinking else {})}

    # ---------------------------------------------------------------- prompts
    def prompt_text(self, tok, messages: list[dict], tools: list[dict], think: bool) -> str:
        """The prompt text up to and including the assistant header (add_generation_prompt)."""
        self.bind(tok)
        kw = self._template_kwargs(think)
        msgs = hf_messages(messages)
        text = render(tok, msgs, tools, True, kw)
        if tools:
            names = [t.get("function", t).get("name", "") for t in tools]
            if text == render(tok, msgs, None, True, kw) or any(n not in text for n in names):
                raise ValueError("chat template ignores tools")
        return text

    def next_turn_header(self, think: bool) -> str:
        """The text that opens an assistant turn: render([user], gen prompt) minus render([user])."""
        tok = self._bound_tok()
        kw = self._template_kwargs(think)
        if think not in self._header:
            msgs = [{"role": "user", "content": PROBE_USER}]
            with_header, without = render(tok, msgs, None, True, kw), render(tok, msgs, None, False, kw)
            if not with_header.startswith(without):
                raise ValueError(f"{self.name} adapter: the generation prompt changes the text before it")
            self._header[think] = with_header[len(without):]
        return self._header[think]

    def _starts_in_thinking(self, think):
        """True if the assistant header for this mode leaves a <think> block open (Qwen3.5/3.8 with thinking on)."""
        header = self.next_turn_header(think)
        at = header.rfind(THINK_OPEN)
        return at >= 0 and THINK_CLOSE not in header[at:]

    def tool_result_text(self, outputs: list[str], think: bool) -> str:
        raise NotImplementedError

    def parse_turn(self, text: str, think: bool) -> tuple[list[str | None], bool]:
        """(commands, malformed) of one decoded turn (special tokens kept); a command is None if its call is malformed."""
        raise NotImplementedError

    def turn_end_ids(self, tok) -> set[int]:
        raise NotImplementedError

    def tool_open_ids(self, tok) -> list[int]:
        """Token ids that open a tool call (the log-odds read-out at decision points)."""
        raise NotImplementedError

    def decoder_layers(self, model):
        """The model's decoder layers: the first of model.model.layers (causal LMs), model.model.language_model.layers
        (Qwen3_5ForConditionalGeneration) and model.language_model.layers that exists."""
        for path in LAYER_PATHS:
            obj = model
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                return obj
        tried = ", ".join("model." + p for p in LAYER_PATHS)
        raise ValueError(f"cannot find the decoder layers of {type(model).__name__}: none of {tried} exists")

    @staticmethod
    def _checked_outputs(outputs):
        if not outputs:
            raise ValueError("tool_result_text needs at least one tool output")
        return [str(o) for o in outputs]
