"""Model adapter base: how one chat model family writes prompts, tool calls, tool results and turn ends.

The engine keeps append-only token sequences (KV cache kept): it appends the raw generated tokens of a turn, then
tool_result_text(outputs, think). So tool_result_text starts right after the turn-end token the model generated, and
ends with next_turn_header(think).

An adapter learns its facts from the tokenizer's chat template, so it must be bound to the tokenizer once: bind(tok).
Methods that take tok bind on their own; the others (tool_result_text, next_turn_header, and parse_turn of the
template-driven adapters) raise RuntimeError until then.

Messages use the pipeline's own form (as v6): {"role": "user", "content"}, {"role": "assistant", "tool_call": command}
and {"role": "tool", "content"}; assistant messages without "tool_call" pass through unchanged (Hugging Face form).
"""

import json
import re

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
_XML_FUNCTION = re.compile(r"<function=([^>\n]*)>(.*)</function>", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([^>\n]*)>(.*?)</parameter>", re.S)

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


def render(tok, messages, tools, add_generation_prompt, think_kwargs):
    """The chat template's text for messages (never tokenized)."""
    return tok.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                   add_generation_prompt=add_generation_prompt, **think_kwargs)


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
    """The command in one <tool_call> body: JSON (v6) or XML (Qwen3.5 and later templates); None if malformed."""
    return parse_xml_call(body) if body.startswith("<function=") else parse_json_call(body)


def parse_tagged_calls(ans):
    """v6 parse of <tool_call> blocks: malformed when a block is not closed or a body does not parse."""
    calls, malformed = [], ans.count("<tool_call>") != len(TC_FULL.findall(ans))
    for m in TC_FULL.finditer(ans):
        command = parse_call_body(m.group(1))
        calls.append(command)
        malformed = malformed or command is None
    return calls, malformed


def detect_tool_format(text):
    """How a rendered probe conversation writes the assistant's bash call: qwen_json, qwen_xml, llama_json or None.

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
    return None


class ModelAdapter:
    """Prompts, tool-call parsing, tool results and turn ends for one chat model family."""

    name = "base"

    def __init__(self, tool_call_regex: str | None = None):
        self._tok = None
        self._header = {}
        self.tool_format = None                         # qwen_json, qwen_xml, llama_json or "regex"
        self._thinking = False
        self.tool_call_regex = re.compile(tool_call_regex, re.S) if tool_call_regex else None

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
        with_tools = render(tok, [{"role": "user", "content": PROBE_USER}], [BASH_TOOL], True, {})
        without = render(tok, [{"role": "user", "content": PROBE_USER}], None, True, {})
        if with_tools == without or "bash" not in with_tools:
            raise ValueError("chat template ignores tools")
        probe = [{"role": "user", "content": PROBE_USER}, {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)]},
                 {"role": "tool", "content": PROBE_OUT}]
        self.tool_format = detect_tool_format(render(tok, probe, [BASH_TOOL], False, {}))

    def _bound_tok(self):
        if self._tok is None:
            raise RuntimeError(f"{self.name} adapter: bind it to its tokenizer first (adapter.bind(tok) or prompt_text)")
        return self._tok

    @property
    def supports_thinking(self) -> bool:
        """True when the chat template takes enable_thinking (Qwen3 family); learned at bind."""
        return self._thinking

    def _think_kwargs(self, think):
        if check_think(think) and not self.supports_thinking:
            raise ValueError(f"{self.name} adapter: this chat template has no thinking switch (enable_thinking); "
                             "use think=False")
        return {"enable_thinking": think} if self.supports_thinking else {}

    # ---------------------------------------------------------------- prompts
    def prompt_text(self, tok, messages: list[dict], tools: list[dict], think: bool) -> str:
        """The prompt text up to and including the assistant header (add_generation_prompt)."""
        self.bind(tok)
        kw = self._think_kwargs(think)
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
        kw = self._think_kwargs(think)
        if think not in self._header:
            msgs = [{"role": "user", "content": PROBE_USER}]
            with_header, without = render(tok, msgs, None, True, kw), render(tok, msgs, None, False, kw)
            if not with_header.startswith(without):
                raise ValueError(f"{self.name} adapter: the generation prompt changes the text before it")
            self._header[think] = with_header[len(without):]
        return self._header[think]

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
        """The model's decoder layers (model.model.layers)."""
        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None:
            raise ValueError(f"cannot find the decoder layers of {type(model).__name__}: it has no model.model.layers")
        return layers

    @staticmethod
    def _checked_outputs(outputs):
        if not outputs:
            raise ValueError("tool_result_text needs at least one tool output")
        return [str(o) for o in outputs]
