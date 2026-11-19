"""OLMo 3 adapter (allenai/Olmo-3*). Untested until smoke test (Task 12).

- Tool calls: pythonic calls inside <function_calls>...</function_calls>, one per line, e.g. bash(command="ls -la").
  The end of each block is found outside Python string literals and outside comments ("#" to the end of the line,
  CR, LF or CRLF; rule 4), so a literal </function_calls> in a string or a comment does not end it. Each closed block is parsed on
  its own with ast as a module (string literals stay whole, even with U+2028 inside). Each statement must be
  bash(command="<string literal>"), else that call is None (malformed); a block that does not parse is [None]. An
  unclosed block is a malformed call (None); an empty block is malformed too.
- Thinking split (rule 1, shared with the other adapters): a turn that opens with <think> is thinking up to the
  first </think>; only the text after it is read.
- Tool results: the template writes them as environment turns (role "tool" is rendered as environment); found by
  template difference as in the generic adapter. The template ends the last assistant turn with eos (<|endoftext|>)
  and earlier ones with <|im_end|>; both end a turn (the model's generation config stops on both).
- System text: with no system message, the allenai/Olmo-3-7B-Instruct template adds its own default system text
  ("You are a helpful function-calling AI assistant. ..." and the function list). It is kept: it is the template's
  default, not text of the pipeline's own.
- No thinking switch (think=True raises ValueError).
"""

from .generic import GenericAdapter


class Olmo3Adapter(GenericAdapter):
    name = "olmo3"

    def __init__(self, tool_call_regex: str | None = None):
        if tool_call_regex is not None:
            raise ValueError("tool_call_regex applies to the generic and olmo2 adapters only, not olmo3")
        super().__init__()

    def _learn(self, tok):
        super()._learn(tok)
        if self.tool_format != "pythonic":
            raise ValueError("olmo3 adapter: the chat template does not write <function_calls> blocks; use another adapter")
