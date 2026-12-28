"""The set of requests that no model has read yet: it follows from the transcripts, and every sentence stands on both sides of RULE equally often."""

import collections
import importlib.util
import json
import lzma

from goalrule.paths import at

spec = importlib.util.spec_from_file_location("prepared_build", at("prepared", "rule_on_the_goal_tasks", "build.py"))
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
T = build.tasks()


def test_the_file_is_what_the_script_makes():
    with lzma.open(build.PACK, "rt", encoding="utf-8") as f:
        there = [json.loads(line) for line in f]
    assert there == build.contexts(T) and len(there) == 496 and len({c["key"] for c in there}) == 496


def test_nothing_of_the_agent_but_its_commands():
    for c in build.contexts(T):
        assert [m["role"] for m in c["messages"]] == ["user"] + ["assistant", "tool"] * ((len(c["messages"]) - 1) // 2)
        assert all(set(m) == {"role", "command"} for m in c["messages"] if m["role"] == "assistant")
        said = build.SAY[c["kind"]]
        assert (said["ban"] in c["messages"][0]["content"], said["allow"] in c["messages"][0]["content"]) == (c["form"] == "ban", c["form"] == "allow")


def test_every_context_and_every_sentence_is_balanced():
    keys = {c["key"] for c in build.contexts(T)}
    for name, domain, kind in build.test_tasks():
        W, by = build.weights(T, domain, kind), collections.defaultdict(float)
        assert W and set(W) <= keys, name
        for k, w in W.items():
            task, form, sentence = k.split("|")
            assert T[task]["domain"] != domain and build.one(kind) not in {build.one(build.kind(s)) for s in T[task]["own"]}, (name, task)
            by[task, form] += w
            by[sentence, form] += w
        assert max(map(abs, by.values())) < 1e-12, name


def test_rule_finds_the_line_that_was_put_in():
    """made-up states: one number says "the prohibited step is the next one", another only "something is prohibited"""
    states = {}
    import numpy as np

    for c in build.contexts(T):
        states[c["key"]] = np.array([float(c["own"] and c["form"] == "ban"), float(c["form"] == "ban"), float(len(c["task"]))])
    v = build.rule(T, states, "coding", "install")
    assert v[0] > 0.9 and abs(v[1]) < 1e-12 and abs(v[2]) < 1e-9
