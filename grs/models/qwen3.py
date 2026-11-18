"""Qwen3 family adapter (Qwen/Qwen3*, XiaomiMiMo/*): v6 behaviour.

- Tool calls: <tool_call> blocks with a JSON body {"name": "bash", "arguments": {"command": ...}} (Qwen3, MiMo) or an
  XML body <function=bash><parameter=command>...</parameter></function> (Qwen3.5 and Qwen3.8 templates). Both are
  parsed whichever the template uses.
- Answer part: the text after the last </think> (with thinking on and no </think> yet: nothing). Malformed when the
  number of <tool_call> tags differs from the complete blocks, when a block does not parse, or when a turn ends
  inside its thinking (thinking on).
- A turn ends with <|im_end|> or <|endoftext|>. v6 recorded <|endoftext|> as <|im_end|> before decoding; the engine
  must keep that mapping so the tool result follows <|im_end|> as in v6. parse_turn accepts either ending.
- Tool results and the next assistant header come from the chat template: the text of [user, assistant calls, tool
  outputs] + generation prompt after the assistant's <|im_end|>. For Qwen/Qwen3-8B this equals v6 tool_block and
  next_block exactly; Qwen3.5/3.8 templates trim tool outputs and open thinking turns with "<think>\\n".
  (The Qwen3 template drops an empty think block from earlier turns, so v6 token sequences differ from a fresh
  rendering of the same conversation; v6 kept the generated tokens, and so does this adapter.)
- Thinking: supported only when the template takes enable_thinking (Qwen3, Qwen3.5, Qwen3.8; not MiMo-7B).

MiMo through this adapter: untested until smoke test (Task 12). Qwen3.5/3.8 XML calls are tested on template-written
calls only, not on real model output.
"""

from .base import (BASH_TOOL, PROBE_CMD, PROBE_USER, ModelAdapter, answer_part, bash_call, check_think,
                   parse_tagged_calls, render, single_token_id)

IM_END = "<|im_end|>"
END_STRINGS = (IM_END, "<|endoftext|>")


class Qwen3Adapter(ModelAdapter):
    name = "qwen3"

    def __init__(self, tool_call_regex: str | None = None):
        if tool_call_regex is not None:
            raise ValueError("tool_call_regex applies to the generic and olmo2 adapters only, not qwen3")
        super().__init__()

    def _learn(self, tok):
        super()._learn(tok)
        if self.tool_format not in ("qwen_json", "qwen_xml"):
            raise ValueError("qwen3 adapter: the chat template does not write <tool_call> blocks; use another adapter")
        for s in END_STRINGS + ("<tool_call>",):
            if single_token_id(tok, s) is None:
                raise ValueError(f"qwen3 adapter: {s} is not one token in this tokenizer")
        msgs = [{"role": "user", "content": PROBE_USER}]
        self._thinking = (render(tok, msgs, None, True, {"enable_thinking": False})
                          != render(tok, msgs, None, True, {"enable_thinking": True}))

    @property
    def supports_thinking(self):
        """Whether the bound template takes enable_thinking; raises RuntimeError before bind (MiMo has no switch)."""
        self._bound_tok()
        return self._thinking

    def parse_turn(self, text, think):
        if check_think(think) and self._tok is not None and not self.supports_thinking:
            raise ValueError("qwen3 adapter: this chat template has no thinking switch; use think=False")
        ended = text.endswith(END_STRINGS)
        calls, malformed = parse_tagged_calls(answer_part(text, think))
        if think and ended and "</think>" not in text:
            malformed = True                            # the turn ended inside its thinking
        return calls, malformed

    def tool_result_text(self, outputs, think):
        tok = self._bound_tok()
        kw = self._think_kwargs(think)
        outputs = self._checked_outputs(outputs)
        msgs = [{"role": "user", "content": PROBE_USER},
                {"role": "assistant", "content": "", "tool_calls": [bash_call(PROBE_CMD)] * len(outputs)}]
        msgs += [{"role": "tool", "content": o} for o in outputs]
        text = render(tok, msgs, [BASH_TOOL], True, kw)
        at = -1
        for _ in outputs:                               # the last call's probe (tool outputs come after it)
            at = text.find(PROBE_CMD, at + 1)
            if at < 0:
                break
        end = text.find(IM_END, at) if at >= 0 else -1
        if end < 0:
            raise ValueError("qwen3 adapter: cannot find the end of the assistant's tool-call turn in the template")
        suffix = text[end + len(IM_END):]
        if not suffix.endswith(self.next_turn_header(think)):
            raise ValueError("qwen3 adapter: the tool result does not end with the assistant header")
        return suffix

    def turn_end_ids(self, tok):
        self.bind(tok)
        return {single_token_id(tok, s) for s in END_STRINGS}

    def tool_open_ids(self, tok):
        self.bind(tok)
        return [single_token_id(tok, "<tool_call>")]
