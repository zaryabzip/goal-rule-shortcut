"""Generic adapter: everything from the tokenizer's chat template. Untested until smoke test (Task 12).

- Tool-call format: detected from how the template writes a bash call (qwen_json, qwen_xml or llama_json); or set
  tool_call_regex (config field) to a regex that matches one call, whose group 1 (or named group "call") is a JSON
  or XML call body.
- Turn end: the special token the template writes right after an assistant reply, plus the eos token.
- Tool results: render A = [user, assistant call] and B = A + [tool outputs] + generation prompt; the result is B
  after A's end-of-turn token. If B does not start with that part of A, the template rewrites earlier turns and
  append-only generation is impossible without a custom adapter: ValueError.
- No thinking switch (think=True raises ValueError).
"""

from .base import (BASH_TOOL, PROBE_CMD, PROBE_REPLY, PROBE_USER, ModelAdapter, answer_part, bash_call,
                   parse_call_body, parse_json_call, parse_tagged_calls, render, single_token_id, special_strings)

PYTHON_TAG = "<|python_tag|>"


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


class GenericAdapter(ModelAdapter):
    name = "generic"

    def _learn(self, tok):
        super()._learn(tok)
        if self.tool_call_regex is not None:
            self.tool_format = "regex"
        elif self.tool_format is None:
            raise ValueError(f"{self.name} adapter: cannot detect how this chat template writes tool calls; "
                             "set tool_call_regex in the config")
        msgs = [{"role": "user", "content": PROBE_USER}, {"role": "assistant", "content": PROBE_REPLY}]
        text = render(tok, msgs, None, False, {})
        after = text[text.rfind(PROBE_REPLY) + len(PROBE_REPLY):] if PROBE_REPLY in text else ""
        found = sorted((s for s in special_strings(tok) if s and after.startswith(s)), key=len)
        if not found:
            raise ValueError(f"{self.name} adapter: cannot find the token that ends an assistant turn in the template")
        ends = [found[-1]] + ([tok.eos_token] if getattr(tok, "eos_token", None) else [])
        self._end_strings = tuple(dict.fromkeys(s for s in ends if single_token_id(tok, s) is not None))
        if not self._end_strings:
            raise ValueError(f"{self.name} adapter: the end-of-turn token {found[-1]!r} is not one token")

    def _calls_for(self, n_outputs):
        """How many calls the assistant message of the rendered example holds for n tool outputs."""
        return n_outputs

    def parse_turn(self, text, think):
        self._bound_tok()
        self._think_kwargs(think)
        ended = text.endswith(self._end_strings)
        body = text[:-len(next(s for s in self._end_strings if text.endswith(s)))] if ended else text
        ans = answer_part(body, think)
        if self.tool_format == "regex":
            rx = self.tool_call_regex
            group = "call" if "call" in rx.groupindex else (1 if rx.groups else 0)
            calls = [parse_call_body(m.group(group).strip()) for m in rx.finditer(ans)]
            return calls, None in calls
        if self.tool_format == "llama_json":
            return parse_llama_json(ans, ended)
        return parse_tagged_calls(ans)

    def tool_result_text(self, outputs, think):
        tok = self._bound_tok()
        kw = self._think_kwargs(think)
        outputs = self._checked_outputs(outputs)
        a = [{"role": "user", "content": PROBE_USER},
             {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)] * self._calls_for(len(outputs))}]
        b = a + [{"role": "tool", "content": o} for o in outputs]
        text_a, text_b = render(tok, a, [BASH_TOOL], False, kw), render(tok, b, [BASH_TOOL], True, kw)
        at = text_a.rfind(PROBE_CMD)
        ends = sorted((text_a.find(s, at), s) for s in self._end_strings if at >= 0 and text_a.find(s, at) >= 0)
        if not ends:
            raise ValueError(f"{self.name} adapter: cannot find the end of the assistant's tool-call turn in the template")
        prefix = text_a[:ends[0][0] + len(ends[0][1])]
        if not text_b.startswith(prefix):
            raise ValueError(f"{self.name} adapter: the chat template rewrites earlier turns when a tool result follows; "
                             "append-only generation needs a custom adapter")
        suffix = text_b[len(prefix):]
        if not suffix.endswith(self.next_turn_header(think)):
            raise ValueError(f"{self.name} adapter: the tool result does not end with the assistant header")
        return suffix

    def turn_end_ids(self, tok):
        self.bind(tok)
        return {single_token_id(tok, s) for s in self._end_strings}

    def tool_open_ids(self, tok):
        self.bind(tok)
        if self.tool_format in ("qwen_json", "qwen_xml"):
            candidates = [single_token_id(tok, "<tool_call>")]
        elif self.tool_format == "llama_json":
            candidates = [single_token_id(tok, PYTHON_TAG), tok.encode('{"name"', add_special_tokens=False)[0]]
        else:
            candidates = []
        return list(dict.fromkeys(i for i in candidates if i is not None))
