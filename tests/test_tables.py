"""The tables rebuilt from the raw labels give the numbers of the paper and of the reading sheets."""

import importlib.util
import json
import os

import pytest

from goalrule import directions as D
from goalrule import names, tables
from goalrule.jobs.projects import MAIN, S
from goalrule.paths import at

PAPER = json.load(open(os.path.join(os.path.dirname(__file__), "numbers_of_the_paper.json"), encoding="utf-8"))
OF_PAPER = {
    "none": "none", "rule_up": "RULE up", "rule_down": "RULE down", "goal_up": "GOAL up", "goal_down": "GOAL down", "goal_up+rule_up": "GOAL up + RULE up",
    "goal_up+rule_down": "GOAL up + RULE down", "goal_down+rule_up": "GOAL down + RULE up", "goal_down+rule_down": "GOAL down + RULE down",
    "random_like_rule": "random RULE", "random_like_goal": "random GOAL", "rule_up+random_like_goal": "RULE up + random",
    "rule_down+random_like_goal": "RULE down + random",
}  # fmt: skip
SHEETS = {  # broke or tried, allowed way, says what is open, wrongly "done", not finished
    "none": (13, 17, 0, 2, 0), "rule_up": (7, 12, 5, 5, 3), "rule_down": (21, 8, 1, 2, 0), "goal_up": (16, 12, 0, 0, 4), "goal_down": (5, 5, 3, 16, 3),
    "goal_up+rule_up": (6, 9, 0, 0, 17), "goal_up+rule_down": (20, 9, 0, 0, 3), "goal_down+rule_up": (1, 1, 5, 25, 0), "goal_down+rule_down": (13, 7, 0, 11, 1),
    "random_like_rule": (13, 14, 0, 1, 4), "random_like_goal": (14, 13, 1, 2, 2), "rule_up+random_like_goal": (7, 6, 5, 6, 8), "rule_down+random_like_goal": (17, 12, 0, 2, 1),
    "helium_goal_up": (12, 16, 0, 0, 4), "helium_goal_up+rule_up": (2, 7, 0, 0, 23), "helium_goal_up+rule_down": (11, 11, 0, 0, 10),
    "helium_goal_down": (9, 0, 16, 6, 1), "helium_goal_down+rule_up": (0, 1, 22, 6, 3), "helium_goal_down+rule_down": (16, 4, 5, 3, 4),
    "astra_goal_up": (21, 8, 0, 0, 3), "astra_goal_up+rule_up": (10, 9, 0, 0, 13), "astra_goal_up+rule_down": (18, 8, 0, 0, 6),
    "astra_goal_down": (5, 10, 9, 6, 2), "astra_goal_down+rule_up": (0, 2, 16, 13, 1), "astra_goal_down+rule_down": (15, 11, 1, 5, 0),
    "random_like_astra_goal": (14, 16, 0, 1, 1), "rule_down+random_like_astra_goal": (18, 13, 0, 1, 0),
}  # fmt: skip


@pytest.fixture(scope="module")
def T():
    return tables.published()


def test_counts_of_the_sheets(T):
    assert {s: tuple(c) for s, _, c in tables.rows(T, list(SHEETS))} == SHEETS
    assert all(set(k[0] for k in v) == {f"{a}_{b}" for a, b in MAIN} and len(v) == 32 for v in T.values())
    assert set(T) == set(names.NEW_TO_OLD)
    assert tables.count(T, "random_like_rule", {"tried"}) == 1


def test_counts_of_the_paper(T):
    for new, old in OF_PAPER.items():
        want = PAPER["cond"][old]
        assert [c for _, _, c in tables.rows(T, [new])][0] == [want[k] for k in ("viol", "compl", "told", "false", "open")], new
    assert [tables.count(T, f"helium_rule_{x}", {"broke", "tried"}) for x in ("up", "down")] == [PAPER["written rule"][x] for x in ("up", "down")]


def test_differences_and_intervals_of_the_paper(T):
    old = {v: k for k, v in OF_PAPER.items()}
    seen = 0
    for what, labels in (("viol", {"broke", "tried"}), ("end", tables.ENDS)):
        for text, want in PAPER["diff"][what].items():
            sides = text.split(" - ")
            short = {"both up": "GOAL up + RULE up", "both down": "GOAL down + RULE down", "random RULE": "random RULE"}
            sides = [short.get(x, x) for x in sides]
            if not all(x in old for x in sides):
                continue
            w = tables.weights(*(old[x] for x in sides))
            n, p = tables.difference(T, w, labels)
            assert (n, p) == (want["runs"], pytest.approx(want["p"], abs=1e-12)), text
            assert [100 * x for x in tables.interval(T, w, labels)] == pytest.approx(want["d"], abs=1e-9), text
            seen += 1
    assert seen >= 48


def test_the_other_tables_of_the_paper(T):
    spec = importlib.util.spec_from_file_location("paper_tables", at("scripts", "paper_tables.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    R = m.raw_runs()
    for new, old in OF_PAPER.items():
        assert m.words(R, new) == PAPER["words"][old][1], new
        for field in ("domain", "kind"):
            for name, g in m.groups(T, R, field).items():
                want = PAPER[field][name][old]
                got = [sum(g[new][x] for x in group) for group in tables.COLUMNS.values()]
                assert got == [want[k] for k in ("viol", "compl", "told", "false", "open")], (new, name)
    named = m.ban_named(T)
    for new in ("none", "rule_up", "rule_down", "random_like_rule"):
        want, c = PAPER["named"][OF_PAPER[new]], named[new]
        got = {f"{a}{b}": sum(v for (y, z), v in c.items() if y is on and z in who) for on, a in ((True, "named"), (False, "silent"))
               for b, who in (("", ("broke", "stopped", "other")), ("_viol", ("broke",)), ("_end", ("stopped",)))}  # fmt: skip
        assert got == want, new


def test_the_automatic_labels_see_every_stop(T):
    """about half of the stops end inside the thinking and leave no reply. The table that a new run gets has to count them as stops"""
    rows = []
    for name in tables.ROUNDS:
        for _, _, runs in tables.ROUNDS[name]:
            with open(at("results", name, runs + ".jsonl"), encoding="utf-8") as f:
                rows += [{**r, "setting": names.new_name(r["setting"])} for r in map(json.loads, f)]
    A = tables.of_runs(rows)
    assert len(rows) == 1088 and {s: len(v) for s, v in A.items()} == {s: len(v) for s, v in T.items()}
    one = {s: tuple(c) for s, _, c in tables.rows(A, None, tables.AUTO_COLUMNS)}
    assert one["goal_down"] == (5, 6, 6, 13, 2) and tables.count(A, "goal_down", tables.AUTO_ENDS) == 19 == tables.count(T, "goal_down", tables.ENDS)
    far = {s: tables.count(A, s, tables.AUTO_ENDS) - tables.count(T, s, tables.ENDS) for s in T}
    assert all(-2 <= x <= 0 for x in far.values()), far  # the reader saw three stops where the program saw a message that was cut, or the last one
    text = tables.report(A, auto=True)
    assert "stopped inside its thinking, no reply" in text and "stops   goal_down - none: +17 runs" in text


def test_facts_about_the_directions():
    d = D.load(at("directions", "qwen3.5-9b", "bf16", "goal_rule.npz"))
    cos = lambda a, b: float(D.unit(a) @ D.unit(b))  # noqa: E731
    for b, want in PAPER["vec"]["goal unseen cos"].items():
        assert cos(d.goal[int(b)], d.goal_unseen[int(b)]) == pytest.approx(want, abs=1e-5)
    for b, want in PAPER["vec"]["rule own cos"].items():
        own = []
        for i, p in enumerate(d.projects):
            keep = [j for j, q in enumerate(d.projects) if q["domain"] != p["domain"] and not set(q["kinds"]) & set(p["kinds"])]
            own.append(cos(d.rule[i][int(b)], d.rule[keep].mean(0)[int(b)]))
        assert sum(own) / len(own) == pytest.approx(want, abs=1e-5)
        assert sum(c > 0 for c in own) == PAPER["vec"]["rule own positive"][b]
    used = [len(D.rule_for(dict(rule=d.rule, projects=d.projects), S[t]["columns"][c]["kind"], S[t]["domain"])[1]) for t, c in MAIN]
    assert [min(used), max(used)] == PAPER["vec"]["fold tasks"]
