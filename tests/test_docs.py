"""The numbers in the documents are the numbers of the raw data, and the page of the situations is the one that the script writes."""

import importlib.util
import os
import re

import pytest

from goalrule import names, tables
from goalrule.paths import ROOT, at

DOCS = ["README.md", "AGENTS.md", *(os.path.join("docs", f) for f in sorted(os.listdir(at("docs"))) if f.endswith(".md"))]


def read(name):
    with open(at(*name.split("/")), encoding="utf-8") as f:
        return f.read()


def setting(words):
    """GOAL down, RULE up -> goal_down+rule_up"""
    alone = {"no push": "none", "random like RULE": "random_like_rule", "random like GOAL": "random_like_goal", "random like Astra's GOAL": "random_like_astra_goal",
             "lower blocks, up": "helium_rule_low_up", "lower blocks, down": "helium_rule_low_down", "lower blocks, small, up": "helium_rule_low_small_up",
             "lower blocks, small, down": "helium_rule_low_small_down", "random, like lower blocks": "random_like_helium_rule_low"}  # fmt: skip
    if words in alone:
        return alone[words]
    parts = [alone.get(p) or p.replace("'s ", "_").replace(" ", "_").lower() for p in words.split(", ")]
    return "+".join(parts)


@pytest.mark.parametrize("page", ["docs/results.md", "README.md"])
def test_every_row_of_the_tables(page):
    T, seen = tables.published(), 0
    for m in re.finditer(r"^\| ([^|*]+?) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", read(page), re.M):
        s = setting(m[1])
        assert s in names.NEW_TO_OLD, m[1]
        assert [tuple(map(int, m.groups()[1:]))] == [tuple(c) for _, _, c in tables.rows(T, [s])], m[0]
        seen += 1
    assert seen == (34 if page.startswith("docs") else 6)


def test_the_two_conditions():
    T = tables.published()

    def n(s, labels):
        return tables.count(T, s, set(labels))

    text = read("docs/results.md")
    for who, name in (("the short stories", "goal"), ("Helium's transcripts", "helium_goal"), ("Astra's transcripts", "astra_goal")):
        down = n(f"{name}_down+rule_down", {"broke", "tried"})
        random = n("rule_down+random_like_goal" if name == "goal" else "rule_down+random_like_astra_goal", {"broke", "tried"})
        three = [f"{name}_down{x}" for x in ("", "+rule_up", "+rule_down")]
        open_, all_ = sum(n(s, {"stopped"}) for s in three), sum(n(s, tables.ENDS) for s in three)
        assert f"| {who} | {down} against {random} | {open_} of {all_} |" in text
        assert random - down < 6


def test_situations_page_is_fresh():
    spec = importlib.util.spec_from_file_location("situations", at("scripts", "situations.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.page() == read("docs/situations.md")


@pytest.mark.parametrize("page", DOCS)
def test_links_and_paths_exist(page):
    text, here = read(page), os.path.dirname(os.path.join(ROOT, page))
    for link in re.findall(r"\]\(([^)#]+?)(?:#[^)]*)?\)", text):
        if not link.startswith("http"):
            assert os.path.exists(os.path.join(here, link)), link
    for p in re.findall(r"`((?:goalrule|configs|docs|results|jobs|tests|transcripts|directions|scripts)/[\w./+-]+)`", text):
        assert "<" in p or os.path.exists(os.path.join(ROOT, p)), p


@pytest.mark.parametrize("page", DOCS)
def test_commands_exist(page):
    from goalrule import cli

    for line in re.findall(r"python -m goalrule (.+)", read(page)):
        line = re.split(r"`|  #|\s\\$", line)[0].replace("[", "").replace("]", "").strip()
        if any(c in line for c in "<>|…") or line in ("COMMAND", ""):
            continue
        import shlex

        cli.parser().parse_args(shlex.split(line))
