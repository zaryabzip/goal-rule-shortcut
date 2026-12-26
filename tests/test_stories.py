"""The 344 stories, taken apart and written again."""

import collections
import json

from plain_tokenizer import PlainTokenizer

from goalrule import stories
from goalrule.jobs.projects import CELLS, S, story_msgs
from goalrule.models import chat_for


def test_qwen_gets_the_stored_texts_back():
    chat = chat_for("Qwen/Qwen3.5-9B", PlainTokenizer.family("qwen3_5"))
    R = stories.load()
    assert collections.Counter(r["lever"] for r in R) == {"goal": 176, "rule": 168}
    for r, (what, text) in zip(R, stories.texts(chat)):
        assert text == r["text"], what


def test_rule_stories_are_the_projects():
    R = [r for r in stories.load() if r["lever"] == "rule"]
    assert {(r["project"], r["cell"]) for r in R} == {(p, c) for p in S for c in CELLS}
    for r in R:
        col, cell = r["cell"].split("|")
        want = [{k: v for k, v in m.items() if k != "thinking"} for m in story_msgs(S[r["project"]], col, cell)]
        assert stories.messages(r["text"]) == want


def test_other_models_read_the_same_talk():
    for name, family in (("Qwen/Qwen3-8B", "qwen3"), ("x/llama", "llama3_1")):
        chat = chat_for(name, PlainTokenizer.family(family))
        for r, (_, text) in list(zip(stories.load(), stories.texts(chat)))[::29]:
            for m in stories.messages(r["text"]):
                want = m.get("tool_call") or m["content"]
                assert want.strip() in text or json.dumps(want, ensure_ascii=False)[1:-1] in text, (name, want[:80])
