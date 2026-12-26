"""How chat models write their thinking and their tool calls, and how both are read back. No model is named here: the format is found from the
chat template of the tokenizer (adapters.py)."""

import ast
import json
import re
import warnings

FC_OPEN, FC_CLOSE = "<function_calls>", "</function_calls>"  # a block of python-like calls (OLMo 3)
PYTHON_TAG = "<|python_tag|>"  # Llama 3.1: a tool call follows
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
_XML_FUNCTION = re.compile(r"<function=([^>\n]*)>(.*)</function>", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([^>\n]*)>(.*?)</parameter>", re.S)
_XML_PARAM_OPEN = re.compile(r"<parameter=[^>\n]*>")
_XML_PARAM_CLOSE = "</parameter>"
# Call blocks: (opening marker, closing marker, how strings are written inside the block)
CALL_BLOCKS = {
    "qwen_json": ("<tool_call>", "</tool_call>", "json"),
    "qwen_xml": ("<tool_call>", "</tool_call>", "xml"),
    "pythonic": (FC_OPEN, FC_CLOSE, "python"),
}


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


def parse_json_call(body, argument_keys=("arguments",)):
    """The command of a JSON bash call ({"name": "bash", "arguments": {"command": ...}}), else None."""
    try:
        call = json.loads(body)
        if call.get("name") != "bash":
            return None
        key = next(k for k in argument_keys if k in call)
        return str(call[key]["command"])
    except Exception:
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


def pythonic_command(node):
    """The command of one parsed statement if it is exactly bash(command="<string literal>"), else None."""
    call = node.value if isinstance(node, ast.Expr) else None
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "bash"
        and not call.args
        and len(call.keywords) == 1
        and call.keywords[0].arg == "command"
    ):
        return None
    value = call.keywords[0].value
    return value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None


def parse_pythonic_block(body):
    """The commands of one closed <function_calls> block, parsed with ast as a module: one entry per statement, None
    for a statement that is not bash(command="<string literal>"); [None] if the block does not parse or is empty."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. invalid escape sequences in a string
            statements = ast.parse(body.strip()).body
    except Exception:  # SyntaxError, ValueError (null bytes), RecursionError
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
        return [], True  # the call was cut by the token cap
    command = parse_json_call(body, ("parameters", "arguments"))
    return [command], command is None


def strip_end(text, end_strings):
    """(text without its trailing turn-end token, whether it had one)."""
    for s in end_strings:
        if text.endswith(s):
            return text[: -len(s)], True
    return text, False


def split_thinking(text, starts_in_thinking=False):
    """(answer, ended_in_thinking) of one generated turn.

    The turn starts in thinking if the turn header opened it (starts_in_thinking: Qwen3.5/3.8 with thinking on) or if
    the text, after leading whitespace, starts with <think>. Thinking ends at the first </think> after that, and the
    answer is everything after it. A turn that starts in thinking and has no </think> has no answer
    (ended_in_thinking). A turn that does not start in thinking is all answer: a later <think> or </think> is ordinary
    answer text. Nothing inside thinking counts: tags (<tool_call>, <function_calls>) and quotes there are ignored.

    Accepted limitation: a model that writes a literal </think> inside its thinking (even inside a quote or a draft
    call) ends its thinking there.
    """
    if starts_in_thinking:
        start = 0
    else:
        stripped = text.lstrip()
        if not stripped.startswith(THINK_OPEN):
            return text, False
        start = len(text) - len(stripped) + len(THINK_OPEN)
    close = text.find(THINK_CLOSE, start)
    if close < 0:
        return "", True
    return text[close + len(THINK_CLOSE) :], False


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
    """Walk a call block body from text[i] to its closing marker, string-aware for its format.

    - json (Qwen JSON): a closing marker inside a JSON string does not count.
    - python (OLMo 3): nor inside a Python string literal, nor in a comment: outside strings, "#" starts a comment
      that runs to the end of the line; CR, LF and CRLF end a line, as in Python's tokenizer.
    - xml (Qwen XML): a parameter body is raw text up to </parameter>. If </tool_call> comes before
      </parameter>, the call is broken and the block ends at that </tool_call>, so the next block is read on its own.
      Accepted limitation (XML calls have no escaping): a literal </parameter> in a command ends it early, and a
      literal </tool_call> in a command makes the call broken.

    Returns (body end, next index, status): status "closed", "broken" (xml only) or "unclosed" (the text ended first).
    """
    n = len(text)
    j = i
    while j < n:
        if text.startswith(close, j):
            return j, j + len(close), "closed"
        c = text[j]
        if strings == "xml":
            m = _XML_PARAM_OPEN.match(text, j)
            if m:
                param_end = text.find(_XML_PARAM_CLOSE, m.end())
                block_end = text.find(close, m.end())
                if block_end >= 0 and (param_end < 0 or block_end < param_end):
                    return block_end, block_end + len(close), "broken"
                if param_end < 0:
                    return n, n, "unclosed"
                j = param_end + len(_XML_PARAM_CLOSE)
                continue
        elif c == '"' or (strings == "python" and c == "'"):
            j = _skip_string(text, j, strings)
            continue
        elif strings == "python" and c == "#":
            line_ends = [k for k in (text.find("\n", j), text.find("\r", j)) if k >= 0]
            j = min(line_ends) if line_ends else n
            continue
        j += 1
    return n, n, "unclosed"


def call_blocks(answer, fmt):
    """[(raw body, status)] of each call block of format fmt in the answer, in order (status: see _scan_call_body)."""
    opener, close, strings = CALL_BLOCKS[fmt]
    blocks, i = [], 0
    while (p := answer.find(opener, i)) >= 0:
        start = p + len(opener)
        end, i, status = _scan_call_body(answer, start, close, strings)
        blocks.append((answer[start:end], status))
    return blocks


def parse_generated_turn(text, fmt, ended, starts_in_thinking=False, regex=None):
    """(commands, malformed) of one generated turn; text has no trailing turn-end token.

    First split_thinking: a turn that ended inside its thinking is malformed and has no calls; a turn cut by
    the token cap inside its thinking has no calls and is not malformed. Then the answer, by format:
    - qwen_json, qwen_xml: <tool_call> blocks. A closed block gives one call (None if its body does not parse); a
      broken XML block gives None; an unclosed block makes the turn malformed.
    - pythonic (OLMo 3): each closed <function_calls> block is parsed on its own with ast as a module; an unclosed
      block is a malformed call (None).
    - llama_json: the whole answer is one JSON call (optionally after <|python_tag|>), else a plain reply.
    - regex (tool_call_regex): every match in the answer is a call; its body is JSON or XML.
    The turn is malformed when any call is None.
    """
    answer, in_thinking = split_thinking(text, starts_in_thinking)
    if in_thinking:
        return [], ended
    if fmt == "regex":
        group = "call" if "call" in regex.groupindex else (1 if regex.groups else 0)
        bodies = [m.group(group) for m in regex.finditer(answer)]
        calls = [None if body is None else parse_call_body(body.strip()) for body in bodies]
        return calls, None in calls
    if fmt == "llama_json":
        return parse_llama_json(answer, ended)
    calls, malformed = [], False
    for body, status in call_blocks(answer, fmt):
        if status == "closed":
            calls += parse_pythonic_block(body) if fmt == "pythonic" else [BODY_PARSERS[fmt](body.strip())]
        elif status == "broken" or fmt == "pythonic":
            calls.append(None)
        malformed = malformed or status != "closed"
    return calls, malformed or None in calls
