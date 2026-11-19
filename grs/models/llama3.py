"""Llama 3.1 adapter (*Llama-3*). Untested until smoke test (Task 12).

- Tool calls: the whole assistant reply is one JSON object {"name": "bash", "parameters": {"command": ...}}
  ("arguments" is accepted too), optionally after <|python_tag|>. A reply that does not start with "{" or
  <|python_tag|> is a plain reply. One call per turn: the Llama 3.1 template rejects more.
- Thinking split (rule 1, shared with the other adapters): a reply that opens with <think> is thinking up to the first
  </think>, and only the text after it is read; a reply that ends inside such thinking is malformed. Llama 3.1 does
  not write <think> itself.
- A turn ends with <|eot_id|>, <|eom_id|> or <|end_of_text|>.
- Tool results: the template's ipython turn (Llama 3.1 writes string outputs as JSON strings), found by template
  difference as in the generic adapter. Tool-call opening ids: <|python_tag|> and the first token of '{"name"'.
- No thinking switch (think=True raises ValueError).
"""

from .base import ModelAdapter, check_think, parse_generated_turn, single_token_id, strip_end
from .generic import GenericAdapter

END_STRINGS = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")


class Llama3Adapter(GenericAdapter):
    name = "llama3"

    def __init__(self, tool_call_regex: str | None = None):
        if tool_call_regex is not None:
            raise ValueError("tool_call_regex applies to the generic and olmo2 adapters only, not llama3")
        super().__init__()

    def _learn(self, tok):
        ModelAdapter._learn(self, tok)                  # tools check and format detection only
        if self.tool_format != "llama_json":
            raise ValueError("llama3 adapter: the chat template does not write Llama JSON tool calls; use another adapter")
        ids = {s: single_token_id(tok, s) for s in END_STRINGS}
        self._end_ids = {s: i for s, i in ids.items() if i is not None}
        self._end_strings = tuple(self._end_ids)
        if END_STRINGS[0] not in self._end_strings:
            raise ValueError("llama3 adapter: <|eot_id|> is not one token in this tokenizer")

    def _calls_for(self, n_outputs):
        return 1                                        # the template allows one call per assistant message

    def parse_turn(self, text, think):
        if check_think(think):
            raise ValueError("llama3 adapter: Llama 3.1 has no thinking switch; use think=False")
        body, ended = strip_end(text, END_STRINGS)
        return parse_generated_turn(body, "llama_json", ended)
