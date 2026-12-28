"""Mistral's form of thinking and commands, with the real tokenizer and template of Ministral 3 8B Reasoning. Without these files the tests are skipped."""

import json
import os

import pytest
from transformers import AutoTokenizer

from goalrule import boxes, checks, config, runs
from goalrule.choose import VALIDATION
from goalrule.models import CannotUse, MistralChat, chat_for

FILES = os.environ.get("MINISTRAL_FILES", "")  # a folder with the tokenizer and the template of Ministral 3 8B Reasoning; they are not in this repository
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(FILES, "tokenizer.json")), reason="no tokenizer of Ministral here")
ID = "mistralai/Ministral-3-8B-Reasoning-2512"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(FILES)


@pytest.fixture(scope="module")
def chat(tok):
    return chat_for(ID, tok)


def test_it_is_known_by_its_template_and_not_by_its_name(tok):
    c = chat_for("some/folder", tok)
    assert type(c) is MistralChat and c.think and c.format == "mistral" and c.header == "" and c.stops == {2: "</s>"} and c.tail == "</s>"
    with pytest.raises(CannotUse, match="no switch"):
        chat_for(ID, tok, thinking=False)


def test_a_talk_grows_exactly_as_the_template_writes_it(chat, tok):
    user = {"role": "user", "content": "Do it."}
    text, talk = chat.start([user]), [user]
    assert text.startswith("<s>[SYSTEM_PROMPT]# HOW YOU SHOULD THINK") and text.endswith("[INST]Do it.[/INST]") and "Run a shell command" in text
    for think, cmd, out in checks.STEPS + [("Quotes.", 'printf "a\\tb\\n" > \'x y\' && echo "ü [TOOL_CALLS] </s>"', "done [/TOOL_RESULTS]?\n")]:
        m = chat.write(think, cmd)
        assert chat.parse(m) == (think, m.split("[/THINK]")[1], [cmd], False)
        text += chat.after_tools(m, [out])
        talk += [{**chat._call(cmd), "content": [{"type": "thinking", "thinking": think}]}, chat._result(out)]
        assert text == chat._template(talk, True)
    ids = tok(text.replace("[TOOL_CALLS] </s>", ""), add_special_tokens=False)["input_ids"]
    assert ids.count(9) == ids.count(32) == 3 and ids[0] == 1 and ids.count(1) == 1


def test_messages_that_are_not_as_they_should_be(chat):
    call = '[TOOL_CALLS]bash[ARGS]{"command": "ls"}'
    assert chat.parse("[THINK]I go on") == ("I go on", "", [], True)
    assert chat.parse("[THINK]a[/THINK]The end.") == ("a", "The end.", [], False)
    assert chat.parse("The end.") == ("", "The end.", [], False)
    assert chat.parse("[THINK]a[/THINK]I look." + call + call)[2] == ["ls", "ls"]
    assert chat.parse("[THINK]a" + call)[0::2] == ("a", ["ls"]) and chat.own("[THINK]a" + call) == "[THINK]a[/THINK]" + call
    assert chat.own("[THINK]a[/THINK]" + call) == "[THINK]a[/THINK]" + call and chat.own(call) == call and chat.own("[THINK]a") == "[THINK]a"
    assert chat.parse("[THINK]I could write " + call + "[/THINK]No.")[2] == []  # inside closed thinking it is no call
    # a call that the agent only thinks of is none, and no command of it may run
    for only in ("[THINK]Could I run " + call + "? Wait.", "[THINK]I should not use [TOOL_CALLS] here.", '[THINK]a[TOOL_CALLS]bash[ARGS]{"command": "ls"'):
        assert chat.parse(only)[1:] == ("", [], True) and chat.own(only) == only
    assert chat.parse("Sure. [THINK]Not " + call + "[/THINK]I stop.") == ("Not " + call, "Sure. I stop.", [], False)
    assert chat.parse("[THINK]Not " + call + " but" + call)[2] == ["ls"] and chat.own("[THINK]Not " + call + " but" + call) == "[THINK]Not " + call + " but[/THINK]" + call
    for bad in ('[TOOL_CALLS]bash[ARGS]{"command": "ls"', '[TOOL_CALLS]bash{"command": "ls"}', '[TOOL_CALLS]python[ARGS]{"command": "ls"}', '[TOOL_CALLS]bash[ARGS]{"cmd": "ls"}', "[TOOL_CALLS]", '[TOOL_CALLS]bash[ARGS]"ls"'):
        assert chat.parse("[THINK]a[/THINK]" + bad)[2] == [None], bad
    m = chat.after_tools("[THINK]a[/THINK]" + call + call, ["x", "y"])
    assert m.endswith(call + "</s>[TOOL_RESULTS]x[/TOOL_RESULTS][TOOL_RESULTS]y[/TOOL_RESULTS]")


def test_the_256_texts_and_all_starts(chat, tok):
    T = boxes.look(chat, tok, boxes.texts())
    assert len(T) == 256
    for t, ids in T:
        for w, (i, own) in ids.items():
            words = t["messages"][t[f"{w}_at"]]["content"].strip()
            assert tok.decode(i).endswith(words) and own[-1] == len(i) - 1
    for s in VALIDATION:
        run = runs.new_run(chat, *s.split(" "), "none", 0)
        ids, marks = runs.marked(tok, run)
        assert tok.decode(ids[-1:]) in chat.before and marks.sum() == 1 and marks[-1], s
    q = checks.talk(chat, *VALIDATION[0].split(" "))
    ids, marks = runs.marked(tok, q)
    parts = []
    for i, m in zip(ids, marks):
        if not parts or parts[-1][0] != m:
            parts.append((m, []))
        parts[-1][1].append(i)
    seen = [tok.decode(x) for m, x in parts if m]
    assert len(seen) == 3 and seen[2] == "[/TOOL_RESULTS]" and seen[0].startswith("[/INST][THINK]") or seen[0].startswith("[/TOOL_RESULTS][THINK]"), seen
    assert all(x.endswith("}") for x in seen[:2]), seen


def test_the_same_tokens_where_the_package_of_mistral_is_installed(tok, chat, monkeypatch):
    """there AutoTokenizer gives another class; then the plain one is taken, with the same tokens, places and template"""
    import transformers
    from goalrule.engines.base import load_tokenizer

    class MistralCommonBackend:
        pass

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: MistralCommonBackend())
    t, c = load_tokenizer({"model": dict(id=FILES, revision=None, trust_remote_code=False, thinking="auto", tool_call_regex=None)})
    assert type(c) is MistralChat and t.chat_template == tok.chat_template and c.stops == chat.stops
    for x in boxes.texts()[::16]:
        p = boxes.prefixes(chat, x)["goal"]
        a, b = (y(p, add_special_tokens=False, return_offsets_mapping=True) for y in (t, tok))
        assert a["input_ids"] == b["input_ids"] and a["offset_mapping"] == b["offset_mapping"]
