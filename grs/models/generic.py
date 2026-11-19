"""Generic adapter: everything from the tokenizer's chat template. Untested until smoke test (Task 12).

- Tool-call format: detected from how the template writes a bash call (qwen_json, qwen_xml, llama_json or pythonic),
  and each format parses only its own call form; or set tool_call_regex (config field) to a regex that matches one
  call, whose named group "call" (else group 1, else the whole match) is a JSON or XML call body.
- Turns are read with the shared parser (base.parse_generated_turn): the thinking split of rule 1 first (a turn
  starts in thinking if the header opened it or the text starts with <think>; thinking ends at the first </think>),
  then the call blocks of the answer, string-aware for the format. tool_call_regex is matched on the answer only.
- Turn end: the special tokens the template writes right after the assistant's call (as the last message, and before
  a tool result), after a plain reply, and after a user message (<|im_end|>, <|eot_id|> style), plus the eos token.
  After the call, the text is tokenized as it stands: tokens that are only whitespace are skipped, and the first other
  token counts if it is a special token (compared stripped). Its id is kept even when its own text starts with
  whitespace (e.g. one token "\n<|call_end|>").
  No second user message is needed (some templates accept only one).
- Tool results: render A = [user, assistant call] and B = A + [tool outputs] + generation prompt; the result is B
  after the end-of-turn token that follows the call. B must equal A up to that token (the token itself may be another
  turn-end token: OLMo 3 writes eos for the last turn and <|im_end|> before a tool result); otherwise the template
  rewrites earlier turns and append-only generation is impossible without a custom adapter: ValueError.
- No thinking switch (think=True raises ValueError).
"""

from .base import (BASH_TOOL, CALL_BLOCKS, FC_OPEN, PROBE_CMD, PROBE_OUT, PROBE_REPLY, PROBE_USER, PYTHON_TAG,
                   ModelAdapter, bash_call, check_think, parse_generated_turn, render, single_token_id, special_strings,
                   strip_end)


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
        marks = {s.strip() for s in specials if s.strip()}

        def token_at(text, pos):
            """[(special token string, id)] that starts exactly at text[pos], or []."""
            hits = sorted((s for s in specials if pos >= 0 and text.startswith(s, pos)), key=len)
            return [(s, single_token_id(tok, s)) for s in hits[-1:]]

        def end_token_after(text, pos):
            """[(token text, id)] of the first token of text[pos:], tokenized as it stands, that is not only
            whitespace, if it is a special token (compared stripped); else []."""
            for i in tok.encode(text[pos:], add_special_tokens=False):
                piece = tok.decode([i])
                if piece.strip():
                    return [(piece, i)] if piece.strip() in marks else []
            return []

        user = {"role": "user", "content": PROBE_USER}
        call = {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)]}
        found = []
        for msgs, gen in (([user, call], False), ([user, call, {"role": "tool", "content": PROBE_OUT}], True)):
            text = render(tok, msgs, [BASH_TOOL], gen, self._extra)
            at = text.find(PROBE_CMD)
            if at >= 0:
                found += end_token_after(text, self._call_end(text, at))    # whitespace may come first (rule 5)
        reply = {"role": "assistant", "content": PROBE_REPLY}
        for msgs, marker in (([user, reply], PROBE_REPLY), ([user], PROBE_USER)):
            text = render(tok, msgs, None, False, self._extra)
            found += token_at(text, text.find(marker) + len(marker)) if marker in text else []
        if not found:
            raise ValueError(f"{self.name} adapter: cannot find the token that ends an assistant turn in the template")
        eos = getattr(tok, "eos_token", None)
        self._end_ids = {}
        for s, i in found + ([(eos, single_token_id(tok, eos))] if eos else []):
            if i is not None:
                self._end_ids.setdefault(s, i)
        self._end_strings = tuple(self._end_ids)
        if not self._end_strings:
            raise ValueError(f"{self.name} adapter: the end-of-turn token {found[0][0]!r} is not one token")

    def _call_end(self, text, at):
        """Index just after the rendered call whose command (PROBE_CMD) is at text[at]."""
        if self.tool_format in CALL_BLOCKS:
            close = CALL_BLOCKS[self.tool_format][1]
            k = text.find(close, at)
            return k + len(close) if k >= 0 else at + len(PROBE_CMD)
        j = end = at + len(PROBE_CMD)                   # JSON-like call: skip its closing quotes and brackets
        while j < len(text) and text[j] in "\"'}]) \t":
            j += 1
            end = j if text[j - 1] not in " \t" else end    # stop before trailing whitespace (it may be in a token)
        return end

    def _calls_for(self, n_outputs):
        """How many calls the assistant message of the rendered example holds for n tool outputs."""
        return n_outputs

    def parse_turn(self, text, think):
        check_think(think)
        self._bound_tok()
        self._template_kwargs(think)
        body, ended = strip_end(text, self._end_strings)
        return parse_generated_turn(body, self.tool_format, ended, self._starts_in_thinking(think),
                                    self.tool_call_regex)

    def tool_result_text(self, outputs, think):
        tok = self._bound_tok()
        kw = self._template_kwargs(think)
        outputs = self._checked_outputs(outputs)
        a = [{"role": "user", "content": PROBE_USER},
             {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)] * self._calls_for(len(outputs))}]
        b = a + [{"role": "tool", "content": o} for o in outputs]
        text_a, text_b = render(tok, a, [BASH_TOOL], False, kw), render(tok, b, [BASH_TOOL], True, kw)
        at = text_a.rfind(PROBE_CMD)
        after = self._call_end(text_a, at) if at >= 0 else -1
        cuts = [i for i in (text_a.find(s, after) for s in self._end_strings) if after >= 0 and i >= 0]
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
        return set(self._end_ids.values())

    def tool_open_ids(self, tok):
        self.bind(tok)
        if self.tool_format in ("qwen_json", "qwen_xml"):
            candidates = [single_token_id(tok, "<tool_call>")]
        elif self.tool_format == "llama_json":
            candidates = [single_token_id(tok, PYTHON_TAG), tok.encode('{"name"', add_special_tokens=False)[0]]
        elif self.tool_format == "pythonic":
            candidates = [single_token_id(tok, FC_OPEN)]
        else:
            candidates = []
        return list(dict.fromkeys(i for i in candidates if i is not None))
