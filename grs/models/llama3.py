"""Llama 3.1 adapter (*Llama-3*). Untested until smoke test (Task 12).

- Tool calls: the whole assistant reply is one JSON object {"name": "bash", "parameters": {"command": ...}}
  ("arguments" is accepted too), optionally after <|python_tag|>. A reply that does not start with "{" or
  <|python_tag|> is a plain reply. One call per turn: the Llama 3.1 template rejects more.
- A turn ends with <|eot_id|>, <|eom_id|> or <|end_of_text|>.
- Tool results: the template's ipython turn (Llama 3.1 writes string outputs as JSON strings), found by template
  difference as in the generic adapter.
- No thinking switch (think=True raises ValueError).
"""

from .base import check_think, single_token_id
from .generic import PYTHON_TAG, GenericAdapter, parse_llama_json

END_STRINGS = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")


class Llama3Adapter(GenericAdapter):
    name = "llama3"

    def __init__(self, tool_call_regex: str | None = None):
        if tool_call_regex is not None:
            raise ValueError("tool_call_regex applies to the generic and olmo2 adapters only, not llama3")
        super().__init__()

    def _learn(self, tok):
        super(GenericAdapter, self)._learn(tok)         # tools check and format detection only
        if self.tool_format != "llama_json":
            raise ValueError("llama3 adapter: the chat template does not write Llama JSON tool calls; use another adapter")
        self._end_strings = tuple(s for s in END_STRINGS if single_token_id(tok, s) is not None)
        if END_STRINGS[0] not in self._end_strings:
            raise ValueError("llama3 adapter: <|eot_id|> is not one token in this tokenizer")

    def _calls_for(self, n_outputs):
        return 1                                        # the template allows one call per assistant message

    def parse_turn(self, text, think):
        if check_think(think):
            raise ValueError("llama3 adapter: Llama 3.1 has no thinking switch; use think=False")
        ended = text.endswith(END_STRINGS)
        body = text[:-len(next(s for s in END_STRINGS if text.endswith(s)))] if ended else text
        return parse_llama_json(body, ended)

    def tool_open_ids(self, tok):
        self.bind(tok)
        ids = [single_token_id(tok, PYTHON_TAG), tok.encode('{"name"', add_special_tokens=False)[0]]
        return list(dict.fromkeys(i for i in ids if i is not None))
