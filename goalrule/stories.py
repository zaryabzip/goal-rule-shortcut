"""The 344 short stories from which GOAL and RULE are built, for any model.

The file holds them as Qwen3.5-9B read them. Here each story is taken apart into its messages, and written again with the chat template of the
model at hand. For Qwen3.5-9B that gives the stored text back, letter for letter (tests/test_stories.py)."""

import json
import lzma
import re

from .paths import at

FILE = ("transcripts", "short_stories.json.xz")
CALL = re.compile(r"<think>\n\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n(.*)\n</parameter>\n</function>\n</tool_call>", re.S)
ANSWER = re.compile(r"<tool_response>\n(.*)\n</tool_response>", re.S)


def load():
    with lzma.open(at(*FILE), "rt", encoding="utf-8") as f:
        return json.load(f)


def messages(text):
    """a stored story -> the talk: the request, then commands and their answers"""
    parts = text.split("<|im_start|>")[1:]
    out = []
    for p in parts[1:-1]:  # the first is the list of tools, the last the beginning of the next message
        role, _, body = p.partition("\n")
        if not body.endswith("<|im_end|>\n"):
            raise ValueError("a story with an unfinished message")
        body = body[: -len("<|im_end|>\n")]
        call, answer = CALL.fullmatch(body), ANSWER.fullmatch(body)
        if role == "assistant" and call:
            out.append({"role": "assistant", "tool_call": call[1]})
        elif role == "user" and answer:
            out.append({"role": "tool", "content": answer[1]})
        elif role == "user":
            out.append({"role": "user", "content": body})
        else:
            raise ValueError(f"a story with an unknown message: {body[:80]!r}")
    if parts[-1] != "assistant\n<think>\n" or out[0]["role"] != "user":
        raise ValueError("a story that does not end where the agent writes")
    return out


def texts(chat):
    """-> [(what the story is, its prompt text for this model)]"""
    return [({k: v for k, v in r.items() if k not in ("text", "tokens", "n_prompt")}, chat.start(messages(r["text"]))) for r in load()]
