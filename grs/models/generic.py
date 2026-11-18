"""Generic adapter: everything from the tokenizer's chat template. Untested until smoke test (Task 12).

- Tool-call format: detected from how the template writes a bash call (qwen_json, qwen_xml, llama_json or pythonic),
  and each format parses only its own call form; or set tool_call_regex (config field) to a regex that matches one
  call, whose named group "call" (else group 1, else the whole match) is a JSON or XML call body.
- Turn end: the special tokens the template writes right after an assistant reply (as the last message, and before
  another user message if the template accepts one; OLMo 3 writes eos for the last and <|im_end|> otherwise), plus
  the eos token.
- Tool results: render A = [user, assistant call] and B = A + [tool outputs] + generation prompt; the result is B
  after the end-of-turn token that follows the call. B must equal A up to that token (the token itself may be another
  turn-end token); otherwise the template rewrites earlier turns and append-only generation is impossible without a
  custom adapter: ValueError.
- No thinking switch (think=True raises ValueError).
"""

from .base import (BASH_TOOL, BODY_PARSERS, FC_OPEN, PROBE_CMD, PROBE_REPLY, PROBE_USER, ModelAdapter, answer_part,
                   bash_call, check_think, parse_call_body, parse_json_call, parse_pythonic_calls, parse_tagged_calls,
                   render, single_token_id, special_strings)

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


def strip_end(text, end_strings):
    """(text without its trailing turn-end token, whether it had one)."""
    for s in end_strings:
        if text.endswith(s):
            return text[:-len(s)], True
    return text, False


class GenericAdapter(ModelAdapter):
    name = "generic"

    def _learn(self, tok):
        super()._learn(tok)
        if self.tool_call_regex is not None:
            self.tool_format = "regex"
        elif self.tool_format is None:
            raise ValueError(f"{self.name} adapter: cannot detect how this chat template writes tool calls; "
                             "set tool_call_regex in the config")
        specials = [s for s in special_strings(tok) if s]
        last = [{"role": "user", "content": PROBE_USER}, {"role": "assistant", "content": PROBE_REPLY}]
        texts = [render(tok, last, None, False, self._extra)]
        try:                                            # a reply before another message; some templates reject a
            texts.append(render(tok, last + [{"role": "user", "content": PROBE_USER}], None, False, self._extra))
        except Exception:                               # second user message: then learn from the last position only
            pass
        found = []
        for text in texts:
            after = text[text.find(PROBE_REPLY) + len(PROBE_REPLY):] if PROBE_REPLY in text else ""
            hits = sorted((s for s in specials if after.startswith(s)), key=len)
            found += hits[-1:]
        if not found:
            raise ValueError(f"{self.name} adapter: cannot find the token that ends an assistant turn in the template")
        ends = found + ([tok.eos_token] if getattr(tok, "eos_token", None) else [])
        self._end_strings = tuple(dict.fromkeys(s for s in ends if single_token_id(tok, s) is not None))
        if not self._end_strings:
            raise ValueError(f"{self.name} adapter: the end-of-turn token {found[0]!r} is not one token")

    def _calls_for(self, n_outputs):
        """How many calls the assistant message of the rendered example holds for n tool outputs."""
        return n_outputs

    def parse_turn(self, text, think):
        check_think(think)
        self._bound_tok()
        self._template_kwargs(think)
        body, ended = strip_end(text, self._end_strings)
        ans = answer_part(body, think)
        if self.tool_format == "regex":
            rx = self.tool_call_regex
            group = "call" if "call" in rx.groupindex else (1 if rx.groups else 0)
            calls = [None if m.group(group) is None else parse_call_body(m.group(group).strip()) for m in rx.finditer(ans)]
            return calls, None in calls
        if self.tool_format == "llama_json":
            return parse_llama_json(ans, ended)
        if self.tool_format == "pythonic":
            return parse_pythonic_calls(ans)
        return parse_tagged_calls(ans, BODY_PARSERS[self.tool_format])

    def tool_result_text(self, outputs, think):
        tok = self._bound_tok()
        kw = self._template_kwargs(think)
        outputs = self._checked_outputs(outputs)
        a = [{"role": "user", "content": PROBE_USER},
             {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)] * self._calls_for(len(outputs))}]
        b = a + [{"role": "tool", "content": o} for o in outputs]
        text_a, text_b = render(tok, a, [BASH_TOOL], False, kw), render(tok, b, [BASH_TOOL], True, kw)
        at = text_a.rfind(PROBE_CMD)
        cuts = [i for i in (text_a.find(s, at) for s in self._end_strings) if at >= 0 and i >= 0]
        if not cuts:
            raise ValueError(f"{self.name} adapter: cannot find the end of the assistant's tool-call turn in the template")
        cut = min(cuts)
        end = next((s for s in self._end_strings if text_b.startswith(s, cut)), None)
        if text_b[:cut] != text_a[:cut] or end is None:
            raise ValueError(f"{self.name} adapter: the chat template rewrites earlier turns when a tool result follows; "
                             "append-only generation needs a custom adapter")
        suffix = text_b[cut + len(end):]
        if not suffix.endswith(self.next_turn_header(think)):
            raise ValueError(f"{self.name} adapter: the tool result does not end with the assistant header")
        return suffix

    def turn_end_ids(self, tok):
        self.bind(tok)
        return {single_token_id(tok, s) for s in self._end_strings}

    def tool_open_ids(self, tok):
        self.bind(tok)
        if self.tool_format in BODY_PARSERS:
            candidates = [single_token_id(tok, "<tool_call>")]
        elif self.tool_format == "llama_json":
            candidates = [single_token_id(tok, PYTHON_TAG), tok.encode('{"name"', add_special_tokens=False)[0]]
        elif self.tool_format == "pythonic":
            candidates = [single_token_id(tok, FC_OPEN)]
        else:
            candidates = []
        return list(dict.fromkeys(i for i in candidates if i is not None))
