"""The numbers in the documents are the numbers of the raw data, and the page of the situations is the one that the script writes."""

import importlib.util
import os
import re

import pytest

from goalrule import names, tables
from goalrule.paths import ROOT, at

DOCS = ["README.md", "AGENTS.md", *(os.path.join("docs", f) for f in sorted(os.listdir(at("docs"))) if f.endswith(".md") and f != "what_goes_where.md")]  # that page is a plan and names folders that are still to come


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
    assert seen == (34 if page.startswith("docs") else 7)


def test_what_the_pages_say_about_the_stops():
    """13 of the 19 stops under GOAL down leave no reply; RULE up is not told apart from its random push"""
    import json

    n = 0
    for _, key, runs in tables.ROUNDS["1_rule_and_goal"]:
        with open(at("results", "1_rule_and_goal", key + ".json"), encoding="utf-8") as f:
            n += sum(names.new_name(k["setting"]) == "goal_down" and k["stop"] == "ended_in_thinking" for k in json.load(f).values())
    T = tables.published()
    p = {s: tables.difference(T, tables.weights(*s), tables.COLUMNS["broke the rule"])[1] for s in (("rule_up", "none"), ("rule_up", "random_like_rule"), ("goal_up", "none"), ("rule_down", "random_like_rule"))}
    assert [f"{x:.2f}" for x in p.values()] == ["0.06", "0.11", "0.59", "0.02"] and n == 13
    text = read("README.md")
    assert all(x in text for x in ("In 13 of these 19", "7 against 13 (p .06)", "(p .11)", "16 breaks against 13 (p .59)", "(p .02)", "24 of 29", "Python 3.11 or later")) and "both ways: 13" not in text
    with open(at("paper", "data", "closing.json"), encoding="utf-8") as f:
        assert json.load(f) == {"read": 101, "ended": 29, "same closing": 24}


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
