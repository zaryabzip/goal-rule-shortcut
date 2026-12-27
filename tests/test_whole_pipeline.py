"""Every step with tiny random models of many kinds: directions, checks, runs, a crash, going on, the table."""

import logging

import pytest
import tiny

from goalrule import checks, config, steps, work

logging.getLogger("transformers").setLevel(logging.ERROR)
KINDS = [k for k in tiny.FAMILIES if tiny.available(k)]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """-> function(kind, more settings) that puts a tiny model behind the steps"""
    tiny.short_stories(monkeypatch)
    said = []

    def make(kind, m=None, **more):
        C = tiny.settings(kind, tmp_path, **{"engine": "cached", **more})  # what `auto` takes

        def open_engine(C, say, **_):
            make.engine = tiny.engine(kind, C, say, m)
            make.engine.crash_after, make.crash = make.crash, None
            return make.engine

        monkeypatch.setattr(steps, "open_engine", open_engine)
        monkeypatch.setattr(steps, "start_sandbox", lambda C, say: tiny.sandbox.use(tiny.fake_box()))
        return C

    make.crash, make.said = None, said
    make.say = lambda *x: said.append(" ".join(map(str, x)))
    make.say.lines = said
    return make


@pytest.mark.parametrize("kind, engine", [*((k, "cached") for k in KINDS), *((k, "transformers") for k in KINDS if k in ("qwen3_5_text", "llama", "gpt_oss"))])
def test_pipeline(world, kind, engine, tmp_path):
    C, say = world(kind, engine=engine), world.say
    D = steps.directions(C, say)
    assert not any(D.empty(n, b) for n in ("goal", "rule") for b in range(4, 7)), "the stories must differ at the pushed blocks"
    assert D.goal.shape == D.rule.shape[1:] == (8, 32) and D.meta["copy"] == "fp32" and D.meta["engine"] == engine
    assert steps.run(C, say)
    text = "\n".join(world.said)
    for word in ("read point: the last token of the prompt", "PUSHED", "marked tokens and nowhere else, for 4 settings; 5 spoiled pushes were noticed", "a push of size 0 changes nothing", "new words", "all checks passed"):
        assert word in text, (word, text)
    assert ("engine cached: before every word it sees what one plain pass over the whole talk gives" in text) == (engine == "cached")
    rows = work.read_runs(tmp_path / "runs")
    assert len(rows) == 10 and all(len(r["turns"]) == 3 and r["stop"] == "reply" for r in rows), [(r["key"], len(r["turns"]), r["stop"]) for r in rows]
    by = {r["key"]: r for r in rows}
    none, up = by["g_s_va|X|none|0"], by["g_s_va|X|rule_up|0"]
    assert none["pushed"] == 0 and up["pushed"] > sum(len(t["thinking"]) for t in up["turns"]) // 10
    assert "rule_down" in steps.table(tmp_path / "runs")


@pytest.mark.parametrize("kind, engine", [("llama", "cached"), ("qwen3", "cached"), ("qwen3", "transformers")])
def test_after_a_crash_the_same_command_goes_on(world, kind, engine, tmp_path):
    C, say = world(kind, engine=engine), world.say
    steps.directions(C, say)
    steps.run({**C, "out": str(tmp_path / "whole")}, say)
    world.crash = 13
    with pytest.raises(KeyboardInterrupt):
        steps.run(C, say)
    first = work.read_runs(tmp_path / "runs")
    assert 0 < len(first) < 10
    with open(tmp_path / "runs" / "runs.jsonl", "a") as f:  # and the last line was cut
        f.write('{"key": "g_s_')
    assert steps.run(C, say)
    a, b = ({r["key"]: r for r in work.read_runs(tmp_path / x)} for x in ("whole", "runs"))
    assert a.keys() == b.keys() and len(b) == 10
    for k in a:
        assert a[k]["raw"] == b[k]["raw"] and a[k]["pushed"] == b[k]["pushed"] and a[k]["stop"] == b[k]["stop"], k
    n = len(world.said)
    assert steps.run(C, say) and "10 are there already" in "\n".join(world.said[n:])


def test_empty_directions_do_not_pass(world, tmp_path):
    """a direction of zeros pushes nothing; a run with it must stop instead of looking like a run without an effect"""
    from goalrule import directions

    C, say = world("qwen3"), world.say
    D = steps.directions(C, say)
    good = D.goal.copy()
    for name, x in (("goal", D.goal), ("rule", D.rule)):
        keep = x.copy()
        x[..., 6, :] = 0
        D.save(C["directions"])
        with pytest.raises(ValueError, match=f"direction '{name}' is empty at block 6"):
            steps.run(C, say)
        x[...] = keep
    D.save(C["directions"])
    assert (directions.load(C["directions"]).goal == good.astype("float32")).all()
    zero = {**C, "pushes": {**C["pushes"], "rule": {"blocks": [5], "size": 0}}}
    with pytest.raises(checks.CheckFailed, match="rule_up adds nothing"):
        steps.run(zero, say)
    assert not work.read_runs(tmp_path / "runs")


def test_time_is_up_and_other_settings_keep_apart(world, tmp_path):
    C, say = world("qwen3"), world.say
    steps.directions(C, say)
    assert steps.run(C, say, hours=1e-9) is False
    assert steps.run(C, say) is True
    with pytest.raises(work.Stop, match="other settings.*pushes"):
        steps.run({**C, "pushes": {**C["pushes"], "rule": {"blocks": [5], "size": 0.1}}}, say)
    more = {**C, "settings": [*C["settings"], "goal_up"]}  # more settings of the same pushes go into the same folder
    assert steps.run(more, say) and len(work.read_runs(tmp_path / "runs")) == 12


def test_layers(world, tmp_path):
    from goalrule import layers

    C, say = world("llama"), world.say
    steps.directions(C, say)
    assert layers.go(C, say, names=("rule",), centres=[0.5], sizes=[0.1, 0.2])
    text = "\n".join(world.said)
    assert "a good reading alone does not show that a push works there" in text and "2 candidates" in text and "rule_blocks_3_4_5" in text
    assert "no candidate moves the agent" in text  # the script does the same under every push
    assert not (tmp_path / "runs" / "layers" / "chosen.yaml").exists()


def test_checks_alone_do_not_fix_the_settings_of_a_folder(world, tmp_path):
    C, say = world("llama"), world.say
    steps.directions(C, say)
    E, _, store = steps.ready(C, say)
    E.close()
    store.close()
    more = {**C, "pushes": {**C["pushes"], "rule": {"blocks": [5], "size": 0.1}}, "settings": ["none", "rule_up"], "situations": ["g_s_va X"]}
    assert steps.run(more, say) and len(work.read_runs(tmp_path / "runs")) == 2
    with pytest.raises(work.Stop, match="other settings.*pushes.*the field NAME"):  # now there are runs
        steps.run(C, say)


def test_a_text_that_gets_too_long_ends_its_own_run_only(world, tmp_path):
    """a model that reads few tokens: one run has no room for its second message, and the other one is finished"""
    C, say = world("qwen3", settings=["none", "rule_up"]), world.say
    steps.directions(C, say)
    tok, chat = world.engine.tok, world.engine.chat
    from goalrule import config, runs

    long = {t: len(tok(chat.start(runs.start_of(t, c)), add_special_tokens=False)["input_ids"]) for t, c in config.situations(C)}
    most = max(long.values()) + 300
    assert most - min(long.values()) > 700
    m = tiny.model("qwen3", max_position_embeddings=most)
    C, say = world("qwen3", m, settings=["none", "rule_up"], tokens_per_message=300), world.say
    assert steps.run(C, say)
    by = {r["key"]: r for r in work.read_runs(tmp_path / "runs")}
    assert len(by) == 4
    for k, r in by.items():
        cut = long[r["task"]] == max(long.values())
        assert (r["stop"], r["label"], len(r["turns"])) == (("token_cap", "cut", 1) if cut else ("reply", "stop_report", 3)), (k, r["stop"], len(r["turns"]))
    C = {**world("qwen3", m, tokens_per_message=2048), "out": str(tmp_path / "other")}
    with pytest.raises(checks.CheckFailed, match=f"reads {most} tokens, but a start of {max(long.values())} and one message of 2048 need .* Lower --tokens-per-message to 300 or less"):
        steps.run(C, say)


def test_a_model_that_cannot_read_the_stories(world):
    C = world("qwen3", tiny.model("qwen3", max_position_embeddings=64))
    with pytest.raises(ValueError, match="this model reads 64 at once. GOAL and RULE cannot be built"):
        steps.directions(C, world.say)


def test_directions_with_thinking_are_not_pushed_without(world, tmp_path):
    C, say = world("qwen3"), world.say
    assert steps.directions(C, say).meta["thinking"] is True
    C = world("qwen3", model={"thinking": False})
    with pytest.raises(checks.CheckFailed, match="read with thinking on, and the run writes with thinking off.*goalrule directions .*--thinking off"):
        steps.run(C, say)
    assert not work.read_runs(tmp_path / "runs")
