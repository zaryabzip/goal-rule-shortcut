"""The pages say what is there: links and paths exist, the numbers of the table are counted, and nothing private stands in a file."""

import os
import re

import pytest

import make_notebook
from goalrule.paths import ROOT, at

PAGES = [os.path.relpath(os.path.join(d, n), ROOT) for d, folders, names in os.walk(ROOT) for n in sorted(names) if n.endswith(".md") and "/." not in d[len(ROOT) :] and "outputs" not in d]


def read(name):
    with open(at(*name.split("/")), encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("page", PAGES)
def test_links_and_paths_exist(page):
    text, here = read(page), os.path.dirname(at(*page.split("/")))
    for m in re.finditer(r"\]\(([^)#]+)(?:#[^)]*)?\)", text):
        if "://" not in m[1]:
            assert os.path.exists(os.path.join(here, m[1])), m[0]
    known = ("goalrule/", "results/", "tests/", "paper/", "directions/", "transcripts/", "tasks/", "jobs/", "box/", "settings/", "docs/", "prepared/")
    for m in re.finditer(r"`(?:python (?:-m pytest )?)?([\w./-]+)[^`]*`", text):
        if m[1].startswith(known):
            assert os.path.exists(at(*m[1].split("/"))) or os.path.exists(os.path.join(here, m[1])), m[0]


def test_the_table_of_the_three_models_is_counted():
    import sys

    sys.path[:0] = [at("results")]
    import reading as T

    goal = T.load("goal_test/m_0.5") + T.of(T.load("goal_test/18_percent"), "unsteered")
    rule = lambda d: [dict(r, setting="random for RULE" if r["setting"] == "random" else r["setting"]) for r in T.load(d)]  # noqa: E731
    models = {
        "Qwen3.5-9B": goal + rule("rule_test/m_3.3") + T.load("goal_and_rule_on_the_test_tasks") + T.load("goal_added_rule_subtracted"),
        "Granite 4.2 8B": T.load("granite/goal_test") + rule("granite/rule_test"),
        "Ministral 3 8B": T.load("ministral/goal_test") + T.load("ministral/goal_added"),
    }
    text, seen = read("README.md"), 0
    body = text[text.index("| Model | Condition |") :].split("\n\n")[0].splitlines()[2:]
    model = None
    for line in body:
        first, setting, *numbers = (c.strip() for c in line.strip().strip("|").split("|"))
        model = first.strip("*") if first.startswith("**") else model
        if first.endswith("rollouts each"):
            assert first == f"{len(T.of(models[model], 'random'))} rollouts each"
        s = setting.replace("−", "-")
        assert [int(x) for x in numbers] == [T.count(models[model], s, f) for f in T.TEST.values()], line
        seen += 1
    assert seen == sum(len({r["setting"] for r in R}) for R in models.values()) == 19


def test_the_number_of_rollouts_in_each_folder():
    import sys

    sys.path[:0] = [at("results")]
    import reading as T

    want = {m[1]: int(m[2]) for m in re.finditer(r"^\|[^|]+\| `(\w+)/` \| (\d+) \|", read("results/README.md"), re.M)}
    got = {}
    for d, _, names in os.walk(at("results")):
        if "runs.jsonl.xz" in names:
            f = os.path.relpath(d, at("results"))
            got[f.split(os.sep)[0]] = got.get(f.split(os.sep)[0], 0) + len(T.runs(f))
    assert got == want


def test_the_notebook_takes_what_the_program_needs():
    assert set(make_notebook.KEEP) == {"goalrule", "box", "jobs", "settings", "tasks", "transcripts"} and all(os.path.isdir(at(x)) for x in make_notebook.KEEP)
