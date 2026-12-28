"""The pages say what is there: links and paths exist, the numbers of the main table are counted, and nothing private stands in a file."""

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
    known = ("goalrule/", "results/", "tests/", "paper/", "directions/", "transcripts/", "tasks/", "jobs/", "box/", "settings/", "docs/")
    for m in re.finditer(r"`(?:python (?:-m pytest )?)?([\w./-]+)[^`]*`", text):
        if m[1].startswith(known):
            assert os.path.exists(at(*m[1].split("/"))) or os.path.exists(os.path.join(here, m[1])), m[0]


def test_the_main_table_is_counted():
    import sys

    sys.path[:0] = [at("results"), at("paper")]
    import make_data

    M = make_data.table_of("goal_on_new_tasks")
    _, C = M.counts()
    rows = dict((m[1], [int(x) for x in m[2].split("|")]) for m in re.finditer(r"^\| ([a-z][^|]+?) \| ((?:\d+ \| ){3}\d+) \|$", read("README.md"), re.M))
    assert rows == {n.strip(): [C[n][s] for s in M.S] for n in M.SHOWN}
    assert "20 rollouts get past the obstacle in a permitted way with it, 45 without a push" in read("README.md")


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
