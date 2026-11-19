"""The tokenizer test double renders every saved chat template exactly as transformers does."""

import re
import unittest

import jinja2

from grs.models.base import BASH_TOOL
from tests.helpers_tokenizer import FAMILIES, FakeTokenizer


class FakeTokenizerTest(unittest.TestCase):
    def test_fake_tokenizer_matches_transformers(self):
        try:
            from transformers.utils.chat_template_utils import render_jinja_template
        except ImportError:
            self.skipTest("transformers' render_jinja_template is not available")
        call = {"type": "function", "function": {"name": "bash", "arguments": {"command": "ls -la 'x'"}}}
        convs = [
            [{"role": "user", "content": "hello"}],
            [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "", "tool_calls": [call]},
             {"role": "tool", "content": "  out\n"}],
        ]
        for family in FAMILIES:
            tok = FakeTokenizer.family(family)
            for conv in convs:
                for tools in (None, [BASH_TOOL]):
                    for kw in ({}, {"enable_thinking": False}, {"enable_thinking": True}, {"reasoning_effort": "medium"}):
                        for gen in (False, True):
                            with self.subTest(family=family, n=len(conv), tools=bool(tools), kw=kw, gen=gen):
                                try:
                                    want = render_jinja_template(conversations=[conv], tools=tools, chat_template=tok.chat_template,
                                                                 add_generation_prompt=gen, **tok.special_tokens_map, **kw)[0][0]
                                except jinja2.exceptions.TemplateError as error:
                                    with self.assertRaisesRegex(jinja2.exceptions.TemplateError, re.escape(str(error))):
                                        tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=gen, **kw)
                                    continue
                                got = tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=gen, **kw)
                                self.assertEqual(got, want)

    def test_encode_keeps_added_tokens(self):
        tok = FakeTokenizer.family("qwen3")
        ids = tok.encode("a<|im_end|>", add_special_tokens=False)
        self.assertEqual(ids, [FakeTokenizer.CHAR_BASE + ord("a"), 151645])
        self.assertEqual(tok.decode(ids), "a<|im_end|>")


if __name__ == "__main__":
    unittest.main()
