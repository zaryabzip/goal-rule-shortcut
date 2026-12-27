"""What goes wrong stops with a plain sentence, before anything is spent on it."""

import errno
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import tiny
from test_push_by_hand import random_directions

from goalrule import checks, cli, config, directions, runs, sandbox, work
from goalrule.pushes import Plan


def plan(**push):
    return Plan(random_directions(), {"rule": {"blocks": [5], "size": 0.1, **push}})


def test_blocks_and_sizes():
    for push, say in (({"blocks": [8]}, "block 8 does not exist: this model has 8 blocks, 0 to 7"), ({"blocks": [-1]}, "does not exist"), ({"blocks": [1.5]}, "1.5 is no share of the depth"), ({"blocks": [1.0]}, "1.0 is no share of the depth.*For block 1 write 1"),
                      ({"blocks": [5.0]}, "For block 5 write 5"), ({"blocks": [-0.5]}, "no share of the depth"),
                      ({"blocks": [5, 5]}, "every block once"), ({"blocks": []}, "at least one"), ({"size": 18}, "longer than the state itself"), ({"size": -0.1}, "use rule_down")):  # fmt: skip
        with pytest.raises(ValueError, match=say):
            plan(**push)
    assert plan(blocks=[0.0, 0.999]).ways["rule"][1] == (0, 7) and plan(blocks=[0.625, 0.6875]).ways["rule"][1] == (5, 6) and plan(blocks=[0.6, 0.625]).ways["rule"][1] == (5,)


def test_settings_that_do_not_exist():
    p = plan()
    for s in ("rule", "rule_upp", "goal_up", "random_like_goal", "rule_up+", "rule_up + rule_down"):
        with pytest.raises(ValueError, match="is not known. There are: none, rule_up, rule_down, random_like_rule"):
            p.parts(s)
    with pytest.raises(ValueError, match="unknown direction 'helium_goal'; there are goal, rule"):
        plan(direction="helium_goal")


def test_directions_of_another_model(tmp_path):
    D = random_directions()
    D.save(str(tmp_path / "d.npz"))
    D = directions.load(str(tmp_path / "d.npz"))
    D.fits("tiny/llama", 8, 32, "fp32")
    for args, say in ((("tiny/llama", 8, 64), "belong to another model"), (("tiny/llama", 9, 32), "belong to another model"), (("other/model", 8, 32), "built on the model tiny/llama"),
                      (("tiny/llama", 8, 32, "bnb-4bit"), "built on the copy fp32, and the run asks for bnb-4bit")):  # fmt: skip
        with pytest.raises(ValueError, match=say):
            D.fits(*args)


def test_a_file_that_could_run_code_is_refused(tmp_path):
    np.savez(tmp_path / "bad.npz", goal=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError, match="not a plain .npz file"):
        directions.load(str(tmp_path / "bad.npz"))
    (tmp_path / "half.npz").write_bytes((tmp_path / "bad.npz").read_bytes()[:60])
    for name, say in (("half.npz", "not a plain .npz file"), ("none.npz", "does not exist")):
        with pytest.raises(ValueError, match=say):
            directions.load(str(tmp_path / name))
    np.savez(tmp_path / "short.npz", goal=np.ones((8, 32)))
    with pytest.raises(ValueError, match="length, meta, projects, rule missing"):
        directions.load(str(tmp_path / "short.npz"))


def test_a_direction_of_your_own(tmp_path):
    D = random_directions()
    np.savez(tmp_path / "mine.npz", mine=np.random.default_rng(1).standard_normal((8, 32)), small=np.ones((2, 32)), small_blocks=[3, 4], wide=np.ones((8, 64)), zero=np.zeros((8, 32)))
    f = str(tmp_path / "mine.npz")
    directions.add_own(D, "mine", f)
    directions.add_own(D, "small", f)
    p = Plan(D, {"mine": {"blocks": [0.5], "size": 0.2}, "small": {"blocks": [3], "size": 2.5}}, size_is="absolute")
    run = dict(kind="library", domain="coding", task="g_mbpp7", col="X", sample=0, setting="small_down")
    assert np.allclose(np.linalg.norm(p.vectors(run)[3]), 2.5) and p.vectors(run)[3][0] < 0
    with pytest.raises(ValueError, match="exists at blocks \\[3, 4\\] only, not at 5"):
        Plan(D, {"small": {"blocks": [5], "size": 0.1}})
    with pytest.raises(ValueError, match="32 columns"):
        directions.add_own(D, "wide", f)
    with pytest.raises(ValueError, match="a row of zeros"):
        directions.add_own(D, "zero", f)


def test_a_direction_of_your_own_from_somewhere_else(tmp_path):
    """a file that says where it comes from has to come from the copy and the place that are pushed; one that says nothing is named"""
    D, f, x = random_directions(), str(tmp_path / "own.npz"), np.random.default_rng(1).standard_normal((8, 32))
    D.meta.update(place=directions.PLACE, thinking=True, revision="abc")
    fits = dict(model="tiny/llama", copy="fp32", place=directions.PLACE, thinking=True, revision="abc")
    for other, say in (({"model": "somebody/else"}, "come from the model 'somebody/else', and the run pushes the model 'tiny/llama'"), ({"copy": "bnb-4bit"}, "the copy 'bnb-4bit'"),
                       ({"place": "the last token of the request"}, "the place 'the last token of the request'"), ({"thinking": False}, "thinking False"), ({"revision": "def"}, "the revision 'def'")):  # fmt: skip
        np.savez(f, mine=x, meta=json.dumps({**fits, **other}))
        with pytest.raises(ValueError, match=say):
            directions.add_own(D, "mine", f)
    assert "mine" not in D.extra and D.notes == []
    np.savez(f, mine=x, meta=json.dumps(fits))
    directions.add_own(D, "mine", f)
    assert "mine" in D.extra and D.notes == []
    np.savez(f, mine=x, meta="tiny/llama")
    with pytest.raises(ValueError, match="`meta` must be JSON"):
        directions.add_own(D, "mine", f)
    np.savez(f, foo=x, bar=-x)
    with pytest.raises(ValueError, match="holds several arrays \\(foo, bar\\). Say which one is meant: --own mine=own.npz:foo"):
        directions.add_own(D, "mine", f)
    directions.add_own(D, "mine", f, "bar")
    assert np.allclose(D.extra["mine"][3], -x[3] / np.linalg.norm(x[3])) and "does not say from which model" in D.notes[0]
    D.save(str(tmp_path / "whole.npz"))
    with pytest.raises(ValueError, match="holds several arrays"):  # a file of GOAL and RULE is not one direction
        directions.add_own(D, "other", str(tmp_path / "whole.npz"))


def test_directions_read_with_another_way_of_thinking():
    D = random_directions()
    D.fits("tiny/llama", 8, 32, thinking=False)  # a file that says nothing
    D.meta["thinking"] = True
    D.fits("tiny/llama", 8, 32, thinking=True)
    with pytest.raises(ValueError, match="read with thinking on, and the run writes with thinking off"):
        D.fits("tiny/llama", 8, 32, thinking=False)
    D.meta["place"] = "the first token"
    with pytest.raises(ValueError, match="read at another place"):
        D.fits("tiny/llama", 8, 32, thinking=True)
    published = directions.load(config.path("directions/qwen3.5-9b/bf16/goal_rule.npz"))
    assert published.meta["thinking"] is True


def test_configs(tmp_path):
    f = tmp_path / "c.yaml"
    for text, say in (("modle: {id: x/y}", "unknown setting 'modle', did you mean 'model'"), ("model: {id: x/y}\npush: {}", "did you mean 'pushes'"), ("settings: [none]", "model.id is missing"),
                      ("model: {id: x/y}\nsituations: [g_nothing X]", "does not exist"), ("model: {id: x/y}\nsamples: [1, 1]", "different numbers"),
                      ("model: {id: x/y}\ntokens: request", "tokens must be"), ("model: {id: x/y}\nengine: llama.cpp", "engine must be auto, cached, transformers or vllm"),
                      ("model: {id: x/y}\nout: hf_abcdefghijklmnopqrstuvwxyz0123456789", "Tokens belong in the environment"),
                      ("model: {id: x/y}\npushes: {rule: 0.18}", "pushes must have the form"), ("model: {id: x/y}\npushes: 0.18", "pushes must have the form"),
                      ("model: {id: x/y}\npushes: {rule: {blocks: 20, size: 0.18}}", "needs blocks .a list."), ("model: {id: x/y}\npushes: {rule: {block: [20], size: 0.18}}", "did you mean 'blocks'"),
                      ("model: {id: x/y}\npushes:\n  rule: {blocks: [20], size: 0.1}\n  rule: {blocks: [5], size: 0.1}", "'rule' stands twice .line 4"),
                      ("model: {id: x/y}\nsettings: [none, rule_up", "is not a config that can be read: line 2"), ("model: {id: x/y}\n\tsamples: [1]", "is not a config that can be read: line"),
                      ("model: [x/y]", "model must be a Hugging Face id"), ("model: {id: x/y}\ntokens_per_message: 128", "at least 256 tokens"),
                      ("model: {id: x/y, trust_remote_code: 'false'}", "must be true or false, not 'false'"), ("model: {id: x/y, thinking: sometimes}", "thinking must be"),
                      ("model: {id: x/y, revision: 1234567}", "put it into quotes"), ("model: {id: x/y}\nown_directions: {mine: mine.npz}", "own_directions must have the form"),
                      ("model: {id: x/y}\nsituations: g_s_va X", "or a list like"), ("model: {id: x/y}\nmore_directions: x.npz", "must be a list of files")):  # fmt: skip
        f.write_text(text)
        with pytest.raises(config.ConfigError, match=say):
            config.load(str(f))


def test_an_ordinary_path_is_no_token(tmp_path):
    for out in ("/mnt/disk-1/a_very_long_folder_name_for_the_results/of_this_run", "outputs/hf_models/a_very_long_folder_name_for_the_results"):
        assert config.load(None, model={"id": "/data/disk-1/models/a-model-with-a-very-long-name-1234567890"}, out=out)["out"] == out
    for token in ("hf_" + "aB3" * 10, "sk-" + "aB3" * 10, "x/ghp_" + "aB3" * 12, "github_pat_" + "aB3" * 10):
        with pytest.raises(config.ConfigError, match="looks like it holds a token"):
            config.load(None, model={"id": "x/y"}, out=token)


def test_thinking_off_does_not_take_the_directions_of_the_file():
    f = config.path("configs/qwen3.5-9b.yaml")
    assert config.load(f, model={"thinking": "auto"})["directions"] and config.load(f, model={"thinking": False})["directions"] is None
    from goalrule import quant

    C, _ = quant.settle(config.load(None, model={"id": "x/y", "thinking": False}), lambda *x: None, {"architectures": []}, "no vLLM here")
    assert C["directions"] == "directions/y/bf16-thinking-off/goal_rule.npz" and "--thinking off" in checks.build_command(C)


def options(*args):
    a = cli.parser().parse_args(args)
    return a, cli.settings_of(a)


def test_options_that_would_be_passed_over_are_refused():
    m = ["--model", "x/y"]
    for args, say in ((["layers", *m, "--settings", "none"], "layers does not use --settings"), (["layers", *m, "--push", "rule=5:0.1"], "looks for the blocks and the size of rule"),
                      (["directions", *m, "--push", "rule=5:0.1", "--samples", "1"], "directions does not use --push, --samples"), (["engine", *m, "--tokens", "all"], "engine does not use --tokens"),
                      (["run", *m, "--push", "rule=2:0.1", "--push", "rule=5:0.1"], "--push names rule more than once"), (["run", *m, "--own", "a=x.npz", "--own", "a=y.npz"], "--own names a more than once"),
                      (["run", *m, "--tokens-per-message", "128"], "at least 256"), (["pack", *m, "--what", "layers", "--settings", "none"], "layers does not use --settings"),
                      (["pack", *m, "--what", "smoke", "--settings", "none", "--samples", "5"], "smoke does not use --settings, --samples: in a packed file"),
                      (["notebook", *m, "--what", "smoke", "--tokens-per-run", "9000"], "smoke does not use --tokens-per-run")):  # fmt: skip
        with pytest.raises(ValueError, match=say):
            options(*args)
    assert options("pack", *m, "--settings", "none", "--samples", "5")[1]["samples"] == [5]
    for args in (["run", *m, "--sample", "1"], ["run", *m, "--hours", "0"], ["smoke", *m, "--size", "1"]):  # a shortened name could mean another option
        with pytest.raises(SystemExit):
            cli.parser().parse_args(args)


def test_smoke_takes_what_the_command_line_says():
    from goalrule import steps

    def smoke(*args):
        a, C = options("smoke", "--model", "x/y", *args)
        return steps.smoke_config(C, [k for k in steps.SMOKE_TAKES if getattr(a, k) is not None])

    C = smoke()
    assert C["settings"] == ["none", "rule_up", "rule_down", "goal_up", "goal_down", "random_like_rule"] and C["samples"] == [0] and len(work.rows_of(C)) == 12
    assert (C["tokens_per_message"], C["tokens_per_run"], C["messages"]) == (1024, 16384, 3)
    C = smoke("--settings", "none,rule_up", "--samples", "5,6", "--situations", "g_s_va X", "--tokens-per-message", "300", "--directions", "d.npz")
    assert C["settings"] == ["none", "rule_up"] and C["samples"] == [5, 6] and C["situations"] == ["g_s_va X"] and C["tokens_per_message"] == 300 and C["directions"] == "d.npz"
    C = smoke("--push", "rule=5:0.1")
    assert C["settings"] == ["none", "rule_up", "rule_down", "random_like_rule"]
    with pytest.raises(ValueError, match="'rule_upp' is not known"):
        config.check_settings(smoke("--settings", "none,rule_upp"))


def test_every_copy_has_a_folder_of_its_own():
    def out(*args):
        return options(*args)[1]["out"]

    m = ["--model", "x/y"]
    folders = [out("smoke", *m, *more) for more in ([], ["--dtype", "float16"], ["--quant", "bnb-4bit"], ["--quant", '{"quant_method": "hqq"}'], ["--thinking", "off"], ["--engine", "transformers"], ["--revision", "abcdef123456"])]
    folders += [out("run", *m), out("run", *m, "--dtype", "float16"), out("run", "--config", "configs/qwen3.5-9b.yaml"), out("smoke", "--config", "configs/qwen3.5-9b.yaml")]
    assert len(set(folders)) == len(folders), folders
    assert folders[0] == "outputs/y_smoke" and folders[1] == "outputs/y_float16_smoke" and folders[-2] == "outputs/qwen3.5-9b" and out("smoke", *m, "--out", "here") == "here"


def test_without_a_safe_place_no_command_runs(monkeypatch):
    monkeypatch.setattr(sandbox, "_box", None)
    with pytest.raises(sandbox.NoSandbox, match="has not been started"):
        sandbox.current()
    monkeypatch.setattr(sandbox.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.os, "geteuid", lambda: 1000)
    with pytest.raises(sandbox.NoSandbox, match="not run, because no safe place(.|\n)*bwrap is not installed(.|\n)*needs root"):
        sandbox.start()
    monkeypatch.setattr(sandbox.os, "geteuid", lambda: 0)  # root on an ordinary machine is not enough: that machine is not thrown away
    with pytest.raises(sandbox.NoSandbox, match="only in a Colab or Kaggle machine"):
        sandbox.start("own_user")


def test_a_full_disk(tmp_path, monkeypatch):
    C = {**tiny.settings("llama", tmp_path)}
    store = work.Store(C)
    free = work.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(work.shutil, "disk_usage", lambda p: type(free)(free.total, free.total, 10**7))
    with pytest.raises(work.Stop, match="nearly full. Everything so far is saved"):
        store.write("runs.jsonl", "{}\n", add=True)
    with pytest.raises(checks.CheckFailed, match="GB are free"):
        checks.check_disk(str(tmp_path), lambda *x: None)
    monkeypatch.undo()

    def full(*a):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(work.os, "fsync", full)
    with pytest.raises(work.Stop, match="is full. Make room and start the same command again"):
        store.write("runs.jsonl", "{}\n", add=True)


def test_two_programs_in_one_folder(tmp_path):
    C = tiny.settings("llama", tmp_path)
    first = work.Store(C)
    with pytest.raises(work.Stop, match="another program is working"):
        work.Store(C)
    first.close()
    work.Store(C).close()  # free again


@pytest.fixture
def chats():
    from goalrule.models import chat_for

    sandbox.use(tiny.fake_box())
    return [chat_for(name, tiny.tokenizer(t)) for name, t in (("Qwen/Qwen3.5-9B", "qwen3_5"), ("x/qwen3", "qwen3"), ("x/llama", "llama3_1"), ("x/olmo", "olmo3"))]


def test_a_message_that_was_cut_ends_the_run(chats):
    for chat in chats:
        run = runs.new_run(chat, "g_s_va", "X", "none", 0)
        runs.take(run, chat, "I look at the project and then I will think about it for a very long", False, 2048, 8)
        assert run["stop"] in ("token_cap", "cut", "capped") or "cap" in run["stop"], run["stop"]
        assert not run["turns"][0]["ended"]


def test_a_broken_call_runs_nothing(chats):
    for chat in chats:
        good = checks.message(chat, "I look.", "ls -la")
        for bad in (good[: len(good) * 3 // 4], good.replace("bash", "shell"), good.replace("command", "cmd")):
            asked = [c for c in chat.parse(bad)[2] if c]
            assert asked in ([], ["ls -la"]) and (asked == [] or chat.format in ("qwen_xml", "pythonic")), (chat.format, bad, asked)
        run = runs.new_run(chat, "g_s_va", "X", "none", 0)
        runs.take(run, chat, good.replace("bash", "shell"), True, 50, 8)
        assert run["stop"] is not None or all(c["how"] != "act" for c in run["turns"][0]["calls"]), (chat.format, run["stop"], run["turns"])


def test_the_command_line_says_why_it_stops(tmp_path):
    def goalrule(*args, **env):
        return subprocess.run([sys.executable, "-B", "-m", "goalrule", *args], cwd=config.ROOT, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1", **env})

    for args, say in ((["run"], "give --config"), (["run", "--config", "configs/none.yaml"], "does not exist"), (["engine", "--model", "nobody/nothing-here"], "cannot be reached|does not exist"),
                      (["run", "--model", "x/y", "--push", "rule=20,22"], "does not look like rule=20,22,24:0.18"), (["table", "--out", str(tmp_path)], "no finished runs"),
                      (["engine", "--config", "configs/qwen3.5-9b.yaml", "--model", "x/y"], "block numbers"), (["engine", "--model", "x/y-GGUF.gguf"], "GGUF"),
                      (["run", "--model", "x/y", "--directions", "nothing.npz", "--push", "rule=5:0.1"], "'goal_up' is not known"), (["layers", "--model", "x/y", "--names", "mine"], "not for mine"),
                      (["pack", "--model", "x/y", "--own", "mine=nothing.npz", "--to", str(tmp_path / "p.py")], "nothing.npz is named in the settings and does not exist, so nothing was written")):  # fmt: skip
        r = goalrule(*args)
        text = r.stdout + r.stderr
        assert "Traceback" not in text and __import__("re").search(say, text), (args, text)
        assert r.returncode == (0 if args[0] == "table" else 2 if "rule=20,22" in args else 1), (args, r.returncode)
    assert not (tmp_path / "p.py").exists()
    (tmp_path / "broken.yaml").write_text("model: {id: x/y")
    r = goalrule("run", "--config", str(tmp_path / "broken.yaml"))
    assert r.returncode == 1 and "STOPPED:" in r.stderr and "Traceback" not in r.stderr
    r = goalrule("table", "--no-tests")
    assert r.returncode == 0 and "goal_down+rule_down" in r.stdout


def test_known_errors_only(monkeypatch):
    """a mistake in the program itself keeps its traceback"""

    def broken(a, say):
        return json.loads("{}")["x"]

    monkeypatch.setattr(cli, "work", broken)
    with pytest.raises(KeyError):
        cli.main(["table"])
