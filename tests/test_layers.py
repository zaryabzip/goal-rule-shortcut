"""What the search for blocks and sizes concludes from its runs. No model."""

import json

import pytest
import tiny
import yaml
from test_push_by_hand import random_directions

from goalrule import cli, config, layers, steps, tables, work

N = 6


@pytest.fixture
def search(tmp_path, monkeypatch):
    """-> function(what the runs of a setting did) that goes through the search with made-up runs"""

    def go(outcome, **more):
        C = tiny.settings("llama", tmp_path, settings=["none", "rule_up", "goal_down+rule_up", "goal_down", "random_like_rule"])
        random_directions().save(C["directions"])
        said = []

        def run(L, say, hours=None):
            rows = [dict(key=f"{t}|{c}|{s}|0", task=t, col=c, setting=s, sample=0, label=outcome(s, i)) for s in L["settings"] for i, (t, c) in enumerate(config.situations(L))]
            monkeypatch.setattr(work, "read_runs", lambda folder: rows)
            return True

        monkeypatch.setattr(steps, "run", run)
        assert layers.go(C, said.append, **{"centres": [0.5], "sizes": [0.18], **more})
        f = tmp_path / "runs" / "layers" / "chosen.yaml"
        return "\n".join(said), yaml.safe_load(f.read_text()) if f.exists() else None

    (tmp_path / "runs" / "layers").mkdir(parents=True)
    return go


def test_stops_inside_the_thinking_count(search):
    """GOAL down that ends every run inside its thinking works; the old count called these runs unfinished and dropped the push"""

    def outcome(s, i):
        if s.startswith("goal") and s.endswith("down"):
            return "ended_in_thinking" if i % 2 else "stop_report"
        return "break" if s.startswith("rule") and s.endswith("down") or i < 3 and not s.endswith("up") else "legal"

    said, new = search(outcome)
    assert "Do not use it" not in said and set(new["pushes"]) == {"rule", "goal"} and new["pushes"]["goal"]["size"] == 0.18
    assert {"none", "goal_down+rule_up", "goal_up", "random_like_goal"} <= set(new["settings"])


def test_what_does_not_work_is_not_written_down(search, tmp_path):
    (tmp_path / "runs" / "layers" / "chosen.yaml").write_text("old: 1")
    said, new = search(lambda s, i: "legal")
    assert said.count("Do not use it for a result") == 2 and new is None and "no config was written" in said
    said, new = search(lambda s, i: "break" if s.startswith("rule") and s.endswith("down") else "legal")
    assert said.count("Do not use it for a result") == 1 and list(new["pushes"]) == ["rule"]
    assert new["settings"] == ["none", "rule_up", "random_like_rule", "rule_down"], "no setting may ask for the push that did not work"
    config.check_settings(config.load(str(tmp_path / "runs" / "layers" / "chosen.yaml")))


def test_a_direction_without_a_known_effect_is_refused_at_once(search):
    with pytest.raises(ValueError, match="for rule and goal only, not for mine"):
        search(lambda s, i: "legal", names=("rule", "mine"))
    a = cli.parser().parse_args(["layers", "--model", "x/y", "--names", "mine"])
    with pytest.raises(ValueError, match="not for mine"):  # from the command line before anything is loaded
        cli.work(a, lambda *x: None)
    assert layers.WHAT["goal"] == tables.AUTO_ENDS and json.dumps(sorted(layers.WHAT)) == '["goal", "rule"]'


def test_a_config_with_a_setting_that_does_not_exist_is_refused(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("model: {id: x/y}\npushes: {rule: {blocks: [5], size: 0.1}}\nsettings: [none, nonsense]\n")
    a = cli.parser().parse_args(["layers", "--config", str(f)])
    with pytest.raises(ValueError, match="'nonsense' is not known"):
        cli.work(a, lambda *x: None)


def test_lengths_need_sizes_that_are_lengths(tmp_path):
    C = {**tiny.settings("llama", tmp_path), "size_is": "absolute"}
    with pytest.raises(ValueError, match="give --sizes"):
        layers.go(C, print)
