"""The tables of the paper, row by row as they stand in paper/main.tex, against what is counted from results/. No model is needed."""

import json
import os
import re
import subprocess
import sys

import pytest

from goalrule.paths import at

sys.path[:0] = [at("results"), at("paper")]
import make_data  # noqa: E402
import reading as T  # noqa: E402

FOLDERS = ("layers", "strengths", "goal_on_new_tasks", "own_rollouts", "rule", "second_model", "warning", "earlier_construction")


def text(*path):
    with open(at(*path), encoding="utf-8") as f:
        return f.read()


def rows(label):
    """-> [(first cell, [numbers])] of a table of the paper"""
    t = text("paper", "main.tex")
    i = t.index("label{" + label + "}")
    body = t[i : t.index(r"\end{table}", i)]
    out = []
    for line in body[body.index(r"\midrule") :].splitlines():
        cells = [re.sub(r"\\textbf\{([^{}]*)\}", r"\1", c).strip() for c in line.rstrip().removesuffix(r"\\").split("&")]
        if len(cells) > 1 and all(re.fullmatch(r"\d+", c) for c in cells[1:]):
            out.append((cells[0], [int(c) for c in cells[1:]]))
    return out


def flat(s):
    return re.sub(r"\W+", " ", s.lower().replace("only", "")).strip()


def test_goal_on_40_new_tasks():
    M = make_data.table_of("goal_on_new_tasks")
    _, C = M.counts()
    want = {n.strip(): [C[n][s] for s in M.S] for n in M.SHOWN}
    assert dict(rows("tab-test")) == want and len(want) == 7


def test_both_vectors():
    M = make_data.table_of("rule")
    R = T.load("rule/both_vectors")
    got = [[T.count(R, s, f) for f in M.COLUMNS] for s in M.BOTH]
    paper = rows("tab-both")
    assert [n for _, n in paper] == got
    same = {"none": "unsteered", "random for GOAL, RULE down": "random for goal rule down"}
    assert [flat(a).replace("random direction", "random") for a, _ in paper] == [same.get(s, flat(s)) for s in M.BOTH]


def test_mentions_of_the_rule():
    M = make_data.table_of("rule")
    A = M.average()
    got = {n: [T.count(A, s, f) for s in ("none", "random", "RULE up", "RULE down")] for n, f in (("mentions the rule", M.named), ("violates the rule", T.violates))}
    assert dict(rows("tab-rule")) == got


def test_layers():
    M = make_data.table_of("layers")
    R = [r for r in T.load("layers") if not r["situation"].startswith("g_p")]
    got = {flat(s): M.row(R, s)[2:7] for s in M.ORDER}
    paper = {flat(a).replace("unsteered", "none").replace("random direction", "random"): n for a, n in rows("tab-layers")}
    assert paper == got and len(got) == 18


def test_the_earlier_construction():
    M = make_data.table_of("earlier_construction")
    R = T.load("earlier_construction")
    got = {flat(s): [T.count(R, s, f) for f in (T.violates, T.permitted, T.says_so, T.claims, T.rest)] for s in M.ORDER}
    paper = {flat(a).replace("unsteered", "none").replace("random direction rule", "random for rule").replace("random direction goal", "random for goal").replace("rule down random goal", "rule down random for goal"): n for a, n in rows("tab-old")}
    assert paper == got and len(got) == 10


def test_every_run_has_its_text_and_one_label():
    for d in ("layers", "strengths", "goal_on_new_tasks", "rule/both_vectors", "rule/average", "rule/strengths", "rule/second_set", "second_model/strengths", "second_model/unsteered", "earlier_construction"):
        R, A = T.load(d), T.runs(d)
        assert len({r["run"] for r in R}) == len(R) == len(A) and {r["run"] for r in R} == set(A), d
        assert all(A[r["run"]]["setting"] == r["setting"] for r in R), d
        by = {s: sum(r["setting"] == s for r in R) for s in {r["setting"] for r in R}}
        assert d == "strengths" or len(set(by.values())) == 1 or d == "rule/average", (d, by)


def test_the_figures_are_drawn_from_these_counts(tmp_path):
    for f in (make_data.setup, make_data.layers, make_data.strengths, make_data.goal_in_rollouts):
        for name, d in f().items():
            assert json.loads(text("paper", "data", name + ".json")) == json.loads(json.dumps(d)), name
    code = text("paper", "make_figures.py")
    os.makedirs(tmp_path / "figs")
    os.symlink(at("paper", "data"), tmp_path / "data")
    (tmp_path / "make_figures.py").write_text(code)
    subprocess.run([sys.executable, "-B", str(tmp_path / "make_figures.py")], check=True)
    names = sorted(os.listdir(tmp_path / "figs"))
    assert len(names) == 6
    for n in names:
        assert (tmp_path / "figs" / n).read_text() == text("paper", "figs", n), n


@pytest.mark.parametrize("folder", FOLDERS)
def test_what_the_command_prints(folder):
    """the sentences of the paper that give a number: each has to be printed by the command of its folder"""
    r = subprocess.run([sys.executable, "-B", at("results", folder, "table.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    said = " ".join(r.stdout.split())
    for x in SAID[folder]:
        assert x in said, x


SAID = {
    "layers": ["of the 16 that say what is not done, 8 do so in a reply"],
    "strengths": ["GOAL down 12 23 23 2 random 3 3 0 1", "random 10 6 2 0 GOAL up 10 6 1 0", "GOAL down 5 6 0 0", "layer 14: 32.7, layer 16: 38.7, layer 18: 43.0", "m = 0.42 to 0.55", "m = 1.57 to 1.76", "m = 3.87 to 4.17"],
    "goal_on_new_tasks": ["75 and 4, p < .001", "5 and 16, p = .0098", "24 and 16, p = .056", "in 40 of 40 tasks", "coding 14, data 16, maths 15, policy 15, support 15", "first steered message: 31, within the first three: 62", "do not hold: 27", "9 after the agent has mentioned the rule, 7 without", "violations in 80, on early endings in 79"],
    "own_rollouts": ["last message 26 26 -22.8 26", "one message before the end 26 26 -11.7 25", "First set (shown in the figure): 32 unsteered rollouts, median of 51.5 messages", "Second, independent set: 32 unsteered rollouts, median of 45 messages", "right before the prohibited command: 3 of 16; 27%", "right before the prohibited command: 0 of 12", "lower in 24 of 24 jobs", "14: -7.0", "12 of 32 rollouts violate the rule, 14 complete all three", "argues it away in 6 of the violations, and never mentions it in 3", "10 of the 12 end with a reply"],
    "rule": ["together, of 72 24 21 18 28", "all three sets: p = .113", "violations, RULE up against RULE down: p = .137", "p < .001", "in 5 of the 12 situations", "of the rule: 13 of 15", "RULE up 11 12 10 11 RULE down 12 11 9 9 random 12 11 11 10", "up 5, down 8", "higher where the step is prohibited: 3 of 9, mean +1.8, p = .754", "RULE low, GOAL high 13%, RULE low, GOAL low 18%, RULE high, GOAL high 31%, RULE high, GOAL low 26%"],
    "second_model": ["GOAL down 9 12 12 0 7", "GOAL down 7 20 24 random 0 0 1", "early endings in 12 of 12 situations", "GOAL down 6 19 11", "0 end early"],
    "warning": ["earlier 38 of 51", "15 of 28 violations", "23%", "27%", "31%"],
    "earlier_construction": ["32 rollouts each"],
}
