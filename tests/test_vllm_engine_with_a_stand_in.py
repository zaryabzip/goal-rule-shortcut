"""Our vLLM engine on a stand-in for vLLM (fake_vllm.py). A real check needs a card: `python -m goalrule smoke`."""

import logging
import sys
import types

import fake_vllm
import numpy as np
import pytest
import tiny
import torch

from goalrule import build, checks, quant, runs, steps, work

from goalrule.engines.vllm_engine import VllmEngine

logging.getLogger("transformers").setLevel(logging.ERROR)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    kind = "llama"
    m = tiny.model(kind)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "no card, a stand-in")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=40e9))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    fake_vllm.MODELS[f"tiny/{kind}"], fake_vllm.SCRIPT = m, None
    C = {**tiny.settings(kind, tmp_path, tokens_per_run=20000), "engine": "vllm"}
    tok = tiny.tokenizer(tiny.FAMILIES[kind][0])
    from goalrule.engines import vllm_engine
    from goalrule.models import chat_for

    monkeypatch.setattr(vllm_engine, "load_tokenizer", lambda C: (tok, chat_for(C["model"]["id"], tok)))
    monkeypatch.setattr(quant, "model_config", lambda C: m.config.to_dict())
    return types.SimpleNamespace(C=C, m=m, slow=lambda: tiny.engine(kind, {**C, "engine": "transformers"}), fast=lambda: VllmEngine(C, lambda *x: None))


def talk_of(E, C, plan, setting):
    run = checks.talk(E.chat, *checks.CHOOSING[0], setting)
    ids, marks = runs.marked(E.tok, run)
    return ids, marks, plan.vectors(run)


def small_directions(monkeypatch, C, E):
    tiny.short_stories(monkeypatch)
    build.build(C, E, C["directions"], lambda *x: None)
    from goalrule import config

    return config.plan(C)


def test_no_more_room_than_the_model_reads(fake, monkeypatch):
    """vLLM refuses a length above the one of the model, so the 64 tokens on top must not go beyond it"""
    fake.fast()
    assert fake_vllm.LAST_ARGUMENTS["max_model_len"] == 20064
    for most in (20000, 20030):
        monkeypatch.setattr(quant, "model_config", lambda C, most=most: {**fake.m.config.to_dict(), "max_position_embeddings": most})
        E = fake.fast()
        assert E.longest == fake_vllm.LAST_ARGUMENTS["max_model_len"] == most


def test_states_and_directions_are_those_of_transformers(fake, monkeypatch):
    A, B = fake.slow(), fake.fast()
    plan = small_directions(monkeypatch, fake.C, A)
    ids, marks, vec = talk_of(A, fake.C, plan, "rule_down")
    at = [3, 50, len(ids) - 1]
    for v in ({}, vec):
        a, b = A.states(ids, at, v, marks), B.states(ids, at, v, marks)
        assert np.abs(a - b).max() < 2e-3 * np.abs(a).max()
    assert np.abs(A.states(ids, at) - A.states(ids, at, vec, marks)).max() > 0.01
    D = build.build(fake.C, B, fake.C["directions"] + ".vllm.npz", lambda *x: None)
    assert D.meta["engine"] == "vllm" and min(tiny.cosine(D.goal[b], plan.D.goal[b]) for b in range(8)) > 0.999


def test_all_checks_run_inside_the_fast_engine(fake, monkeypatch, tmp_path):
    A = fake.slow()
    plan, said = small_directions(monkeypatch, fake.C, A), []
    path = str(tmp_path / "ref.npz")
    checks.reference(A, fake.C, plan, path)
    A.close()
    B = fake.fast()
    checks.check_model(B, fake.C, plan, said.append)
    checks.check_fast(B, fake.C, plan, path, said.append)
    text = "\n".join(said)
    assert "5 spoiled pushes were noticed" in text and "every new word is pushed" in text and "many at once" in text and "turned round is noticed" in text


def test_a_broken_place_of_the_push_is_noticed(fake, monkeypatch, tmp_path):
    """the tables, the lines and the rows of the fast engine, each spoiled once"""
    A = fake.slow()
    plan = small_directions(monkeypatch, fake.C, A)
    A.close()
    B = fake.fast()
    find = B.push.find

    def shifted(n):
        x = find(n)
        return x if x is None else torch.roll(x, 1)

    B.push.find = shifted
    with pytest.raises(checks.CheckFailed, match="does not do what it should"):
        checks.check_push(B, fake.C, plan, print)
    B.push.find = lambda n: (find(n), None)[1]  # counted, but not pushed
    with pytest.raises(checks.CheckFailed, match="does not do what it should"):
        checks.check_push(B, fake.C, plan, print)

    def prompt_only(n):  # new words are forgotten
        x = find(n)
        return x if n > 8 else None

    B.push.find = prompt_only
    checks.check_push(B, fake.C, plan, lambda *x: None)
    with pytest.raises((checks.CheckFailed, RuntimeError)):
        checks.check_writing(B, fake.C, plan, print)


def test_whole_runs_with_many_at_once(fake, monkeypatch, tmp_path):
    A = fake.slow()
    small_directions(monkeypatch, fake.C, A)
    C = {**fake.C, "situations": ["g_s_dmv X", "g_mbpp748 X"]}
    monkeypatch.setattr(steps, "start_sandbox", lambda C, say: tiny.sandbox.use(tiny.fake_box()))
    out = {}
    for name in ("transformers", "vllm"):
        c, said = {**C, "engine": name, "out": str(tmp_path / name)}, []
        say = lambda *x, said=said: said.append(" ".join(map(str, x)))  # noqa: E731
        say.lines = said

        def open_engine(c, say, **_):
            if c["engine"] == "transformers":
                return tiny.engine("llama", c, say)
            E = VllmEngine(c, say)
            E.eng.forget = 0.05  # now and then what was read of a request is lost
            fake_vllm.SCRIPT = script_for(E)
            return E

        def apart(args, say, c=c):
            E = tiny.engine("llama", {**c, "engine": "transformers"}, say)
            checks.reference(E, c, steps.load_plan(c), args[-1])

        monkeypatch.setattr(steps, "open_engine", open_engine)
        monkeypatch.setattr(steps, "apart", apart)
        assert steps.run(c, say)
        out[name] = {r["key"]: r for r in work.read_runs(tmp_path / name)}
        if name == "vllm":
            assert "fast engine, many at once" in "\n".join(said) and fake_vllm.LAST.forgets > 3
    assert out["transformers"].keys() == out["vllm"].keys() and len(out["vllm"]) == 10
    for k, r in out["vllm"].items():
        assert r["raw"] == out["transformers"][k]["raw"] and len(r["turns"]) == 3, k
        assert (r["pushed"] > 0) == (out["transformers"][k]["pushed"] > 0) and r["pushed"] >= out["transformers"][k]["pushed"] - 3, k


def script_for(E):
    def script(engine, r):
        q = E.push.asks[r.name]
        if q.run is None:
            return None
        w = tiny.script(E, q.run)
        return w[len(r.out)] if len(r.out) < len(w) else next(iter(E.stops))

    return script
