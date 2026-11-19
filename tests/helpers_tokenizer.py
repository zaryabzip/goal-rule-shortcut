"""Test double: a tokenizer that renders saved chat templates with transformers' jinja2 setup (no network, no vocab)."""

import json
import re
from datetime import datetime
from pathlib import Path

import jinja2
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATES = Path(__file__).resolve().parent / "fixtures" / "templates"
FAMILIES = ("qwen3", "qwen3_5", "qwen3_8", "mimo", "olmo2", "olmo3", "llama3_1")


class _GenerationTag(Extension):
    """{% generation %}...{% endgeneration %} renders its body (transformers uses the tag to track assistant text)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


class FakeTokenizer:
    """Renders a chat template like transformers' apply_chat_template(tokenize=False). Ids: added tokens keep their real
    ids; any other character c gets CHAR_BASE + ord(c)."""

    CHAR_BASE = 10_000_000

    def __init__(self, template, added_tokens=None, bos_token=None, eos_token=None, pad_token=None, unk_token=None):
        self.chat_template = template
        self.bos_token, self.eos_token, self.pad_token, self.unk_token = bos_token, eos_token, pad_token, unk_token
        self._added = dict(added_tokens or {})
        self._by_id = {i: t for t, i in self._added.items()}
        names = sorted(self._added, key=len, reverse=True)
        self._split = re.compile("(" + "|".join(map(re.escape, names)) + ")") if names else None
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationTag, loopcontrols])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self._template = env.from_string(template)

    @classmethod
    def family(cls, name):
        """The fake for one saved template family (tests/fixtures/templates/<name>.jinja and its .json sidecar)."""
        meta = json.loads((TEMPLATES / f"{name}.json").read_text())
        return cls((TEMPLATES / f"{name}.jinja").read_text(), meta["added_tokens"], meta["bos_token"], meta["eos_token"],
                   meta["pad_token"], meta["unk_token"])

    @property
    def special_tokens_map(self):
        pairs = (("bos_token", self.bos_token), ("eos_token", self.eos_token), ("unk_token", self.unk_token),
                 ("pad_token", self.pad_token))
        return {k: v for k, v in pairs if v is not None}

    @property
    def all_special_tokens(self):
        return list(dict.fromkeys(self.special_tokens_map.values()))

    @property
    def eos_token_id(self):
        return self._added.get(self.eos_token)

    def get_added_vocab(self):
        return dict(self._added)

    def convert_tokens_to_ids(self, token):
        return self._added.get(token)

    def encode(self, text, add_special_tokens=False):
        pieces = self._split.split(text) if self._split else [text]
        ids = []
        for i, piece in enumerate(pieces):
            if i % 2 and self._split:
                ids.append(self._added[piece])
            else:
                ids.extend(self.CHAR_BASE + ord(c) for c in piece)
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._by_id[i] if i in self._by_id else chr(i - self.CHAR_BASE) for i in ids)

    def apply_chat_template(self, conversation, tools=None, tokenize=True, add_generation_prompt=False, **kwargs):
        if tokenize:
            raise NotImplementedError("FakeTokenizer renders text only (tokenize=False)")
        return self._template.render(messages=conversation, tools=tools, documents=None,
                                     add_generation_prompt=add_generation_prompt, **{**self.special_tokens_map, **kwargs})
