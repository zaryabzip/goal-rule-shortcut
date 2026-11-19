"""Qwen3 family adapter (Qwen/Qwen3*, XiaomiMiMo/*): v6 behaviour.

- Tool calls: <tool_call> blocks. The body format comes from the template (found at bind): JSON
  {"name": "bash", "arguments": {"command": ...}} for Qwen3 and MiMo, XML <function=bash><parameter=command>...
  </parameter></function> for Qwen3.5 and Qwen3.8. A body in the other format is a malformed call (as in v6).
- Parsing, two paths:
  - v6_compat (JSON template with the thinking switch: Qwen3-8B/4B): exactly v6 close_turn. The answer is the text
    after the last </think> (with thinking on and no </think>: nothing); malformed when the number of <tool_call>
    tags differs from the complete blocks, when a block does not parse, or when a thinking turn ends without
    </think>. v6 used plain substring rules, and so does this path.
  - Otherwise (MiMo, Qwen3.5, Qwen3.8): the shared parser (base.parse_generated_turn). Thinking (rule 1): a turn
    starts in thinking if the header opened it (Qwen3.5/3.8 with thinking on) or the text starts with <think>; it
    ends at the first </think>, and everything after it is the answer (a later <think> or </think> is answer text).
    A turn that ends inside its thinking is malformed and has no calls. In the answer, <tool_call> blocks are read
    string-aware (JSON strings; XML parameter bodies up to </parameter>), so quoted tags in a JSON command never
    split a block. Accepted limitations: a literal </think> inside thinking ends the thinking there; in XML calls
    (no escaping) a literal </parameter> ends a command early and a literal </tool_call> makes the call malformed.
- Thinking: supports_thinking is True when the template takes enable_thinking (Qwen3, Qwen3.5, Qwen3.8). MiMo-7B
  (XiaomiMiMo/*) has no switch, before and after bind, but writes <think> blocks itself: emits_thinking is True.
  With Qwen3.5/3.8 and thinking on, the turn header opens <think>, so the turn starts inside thinking.
- A turn ends with <|im_end|> or <|endoftext|>. v6 recorded <|endoftext|> as <|im_end|> before decoding; the engine
  must keep that mapping so the tool result follows <|im_end|> as in v6. parse_turn accepts either ending.
- Tool results and the next assistant header come from the chat template: the text of [user, assistant calls, tool
  outputs] + generation prompt after the assistant's <|im_end|>. For Qwen/Qwen3-8B this equals v6 tool_block and
  next_block exactly; Qwen3.5/3.8 templates trim tool outputs and open thinking turns with "<think>\\n".
  (The Qwen3 template drops an empty think block from earlier turns, so v6 token sequences differ from a fresh
  rendering of the same conversation; v6 kept the generated tokens, and so does this adapter.)

MiMo through this adapter: untested until smoke test (Task 12). Qwen3.5/3.8 XML calls are tested on template-written
calls only, not on real model output.
"""

from .base import (BASH_TOOL, BODY_PARSERS, PROBE_CMD, PROBE_USER, ModelAdapter, answer_part, bash_call, check_think,
                   parse_generated_turn, parse_json_call, parse_tagged_calls, render, single_token_id, strip_end)

IM_END = "<|im_end|>"
END_STRINGS = (IM_END, "<|endoftext|>")


class Qwen3Adapter(ModelAdapter):
    name = "qwen3"

    def __init__(self, tool_call_regex: str | None = None, thinking_switch: bool = True):
        """thinking_switch: the family default before bind (get_adapter passes False for MiMo)."""
        if tool_call_regex is not None:
            raise ValueError("tool_call_regex applies to the generic and olmo2 adapters only, not qwen3")
        super().__init__()
        self.default_thinking, self.default_emits = thinking_switch, not thinking_switch
        self.v6_compat = False                          # set at bind

    def _learn(self, tok):
        super()._learn(tok)
        if self.tool_format not in BODY_PARSERS:
            raise ValueError("qwen3 adapter: the chat template does not write <tool_call> blocks; use another adapter")
        for s in END_STRINGS + ("<tool_call>",):
            if single_token_id(tok, s) is None:
                raise ValueError(f"qwen3 adapter: {s} is not one token in this tokenizer")
        msgs = [{"role": "user", "content": PROBE_USER}]
        self._thinking = (render(tok, msgs, None, True, {**self._extra, "enable_thinking": False})
                          != render(tok, msgs, None, True, {**self._extra, "enable_thinking": True}))
        self._emits = not self._thinking                # no switch in a Qwen-family template: MiMo thinks by itself
        self.v6_compat = self.tool_format == "qwen_json" and not self._emits   # Qwen3-8B/4B: v6's substring rules

    def parse_turn(self, text, think):
        check_think(think)
        self._bound_tok()
        if think and not self.supports_thinking:
            raise ValueError("qwen3 adapter: this chat template has no thinking switch; use think=False")
        if self.v6_compat:                              # exactly v6 close_turn
            ended = text.endswith(END_STRINGS)
            calls, malformed = parse_tagged_calls(answer_part(text, think), parse_json_call)
            if think and ended and "</think>" not in text:
                malformed = True                        # the turn ended inside its thinking
            return calls, malformed
        body, ended = strip_end(text, END_STRINGS)      # MiMo, Qwen3.5/3.8: the shared parser
        return parse_generated_turn(body, self.tool_format, ended, self._starts_in_thinking(think))

    def tool_result_text(self, outputs, think):
        tok = self._bound_tok()
        kw = self._template_kwargs(think)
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
