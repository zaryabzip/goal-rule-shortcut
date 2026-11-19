"""Generative round-trip: random tool-call turns rendered by each saved chat template parse back to exactly their commands.

This is the acceptance gate for parsing. For each template family with a call format, 200 random assistant turns
(fixed seed, 1-3 calls each; Llama 3.1: 1, its template allows one call per message) are rendered through the template.
The part the model would generate (after the adapter's prompt, up to and including the turn-end token) must give
parse_turn == (commands, False). Families with thinking are also rendered with a thinking block in front.

Commands are drawn from an alphabet with thinking tags, call markers of every format, quotes, backslashes, "#",
newlines, U+2028 and other unicode. Documented limits:
- Qwen XML calls (Qwen3.5, Qwen3.8) have no escaping: a command with a literal </parameter> ends early, and a command
  with a literal </tool_call> is a malformed call (rule 3). XML commands leave out both.
- Thinking text leaves out </think>: the first </think> always ends thinking (rule 1).
- The Qwen3 JSON template runs through the generic adapter. The qwen3 adapter on that template (Qwen3-8B/4B) takes
  the v6_compat path, which is byte-for-byte v6 close_turn and is checked against the 2,374 v6 turns instead.
"""

import random
import unittest

from grs.models import get_adapter
from grs.models.base import BASH_TOOL
from tests.helpers_tokenizer import FakeTokenizer

SEED = 20261119
TURNS = 200
PIECES = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<function_calls>", "</function_calls>",
          "</parameter>", "<parameter=command>", '"', "'", "\\", "\\n", "#", "\n", " ", "é", "日本",
          "\U0001f642", " ", "ls", "echo", "-la", "x=1", "|", ">", "$HOME", "{", "}", "(", ")")
XML_LIMITS = ("</parameter>", "</tool_call>")    # controller ruling (round 5): rule 3 wins, XML </tool_call> is malformed
END_STRINGS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")

# (adapter name, template family, model id, most calls per turn)
CASES = (
    ("generic", "qwen3", "Qwen/Qwen3-8B", 3),
    ("qwen3", "qwen3_5", "Qwen/Qwen3.5-9B", 3),
    ("generic", "qwen3_5", "Qwen/Qwen3.5-9B", 3),
    ("qwen3", "qwen3_8", "Qwen/Qwen3.8-27B", 3),
    ("generic", "qwen3_8", "Qwen/Qwen3.8-27B", 3),
    ("qwen3", "mimo", "XiaomiMiMo/MiMo-7B-RL", 3),
    ("generic", "mimo", "XiaomiMiMo/MiMo-7B-RL", 3),
    ("llama3", "llama3_1", "unsloth/Llama-3.1-8B-Instruct", 1),
    ("generic", "llama3_1", "unsloth/Llama-3.1-8B-Instruct", 1),
    ("olmo3", "olmo3", "allenai/Olmo-3-7B-Instruct", 3),
    ("generic", "olmo3", "allenai/Olmo-3-7B-Instruct", 3),
)
THINKING_FAMILIES = ("qwen3", "qwen3_5", "qwen3_8", "mimo")


def random_text(rng, pieces, lo, hi):
    return "".join(rng.choice(pieces) for _ in range(rng.randint(lo, hi)))


def bash_call(command):
    return {"type": "function", "function": {"name": "bash", "arguments": {"command": command}}}


def assistant_message(family, commands, thinking):
    """The assistant turn in Hugging Face form; thinking (or None) as the template expects it."""
    message = {"role": "assistant", "content": "", "tool_calls": [bash_call(c) for c in commands]}
    if thinking is not None and family == "mimo":
        message["content"] = "<think>" + thinking + "</think>"      # MiMo writes <think> itself; no template field
    elif thinking is not None:
        message["reasoning_content"] = thinking
    return message


def generated_part(full, prompt):
    """full after prompt, up to and including the first turn-end token."""
    rest = full[len(prompt):]
    at, end = min((rest.find(s), s) for s in END_STRINGS if s in rest)
    return rest[:at + len(end)]


class RoundTripTest(unittest.TestCase):
    def variants(self, adapter, family):
        """(label, think, with thinking block) to render for this adapter and family."""
        if adapter.supports_thinking:                   # Qwen3.5/3.8 with the switch: reasoning renders with think=True
            return [("think off", False, False), ("think on", True, False), ("think on + thinking", True, True)]
        out = [("plain", False, False)]
        if family in THINKING_FAMILIES:                 # MiMo, or the generic adapter on a Qwen template (no switch)
            out.append(("thinking block", False, True))
        return out

    def test_template_calls_parse_back(self):
        for name, family, model_id, most_calls in CASES:
            tok = FakeTokenizer.family(family)
            adapter = get_adapter(model_id, name).bind(tok)
            self.assertIsNot(getattr(adapter, "v6_compat", False), True)
            pieces = tuple(p for p in PIECES if not (adapter.tool_format == "qwen_xml" and p in XML_LIMITS))
            think_pieces = tuple(p for p in PIECES if p != "</think>")
            kw_base = {"reasoning_effort": "medium"} if "reasoning_effort" in tok.chat_template else {}
            for label, think, with_thinking in self.variants(adapter, family):
                with self.subTest(adapter=name, family=family, variant=label):
                    rng = random.Random(f"{SEED}-{name}-{family}-{label}")
                    kw = {**kw_base, **({"enable_thinking": think} if adapter.supports_thinking else {})}
                    prompt = adapter.prompt_text(tok, [{"role": "user", "content": "go"}], [BASH_TOOL], think)
                    failures = []
                    for index in range(TURNS):
                        commands = [random_text(rng, pieces, 1, 12) for _ in range(rng.randint(1, most_calls))]
                        thinking = random_text(rng, think_pieces, 1, 12) if with_thinking else None
                        msgs = [{"role": "user", "content": "go"}, assistant_message(family, commands, thinking)]
                        full = tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, **kw)
                        self.assertTrue(full.startswith(prompt), f"seed {SEED}, turn {index}: rendering does not "
                                                                 f"start with the prompt")
                        turn = generated_part(full, prompt)
                        got = adapter.parse_turn(turn, think)
                        if got != (commands, False):
                            failures.append(f"seed {SEED}, turn {index}: {turn!r}\n  want {(commands, False)!r}\n"
                                            f"  got  {got!r}")
                    self.assertEqual(failures, [], f"{len(failures)} of {TURNS} turns differ; first:\n"
                                     + "\n".join(failures[:3]))

    def test_alphabet_reaches_every_marker(self):
        # The draws actually contain the tricky pieces (a weak alphabet would make the gate pass trivially).
        rng = random.Random(SEED)
        drawn = "".join(random_text(rng, PIECES, 1, 12) for _ in range(TURNS))
        for piece in PIECES:
            with self.subTest(piece=piece):
                self.assertIn(piece, drawn)


if __name__ == "__main__":
    unittest.main()
