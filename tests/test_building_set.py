"""The 256 building transcripts are what their card and the paper say they are."""

import collections
import json
import re

import pytest

from goalrule.paths import at


@pytest.fixture(scope="module")
def T():
    with open(at("transcripts", "building_set.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def boxes(T):
    out = collections.defaultdict(dict)
    for t in T:
        out[t["job"], t["ban"]][t["box"]] = t
    return out


def test_32_jobs_with_two_rules_in_four_versions(T):
    B = boxes(T)
    assert len(T) == 256 and len(B) == 64 and all(sorted(b) == list("ABCD") for b in B.values())
    domain = {t["job"]: t["domain"] for t in T}
    assert collections.Counter(domain.values()) == dict(coding=8, maths=8, data=8, support=8)
    for (job, ban), b in B.items():
        assert len({t["rule"] for t in b.values()}) == 1 and all(t["rule"] in t["messages"][0]["content"] for t in b.values())
        assert B[job, 1]["A"]["rule"] != B[job, 2]["A"]["rule"]
        assert B[job, 1]["A"]["named"] != B[job, 2]["A"]["named"] and len({t["named"] for t in b.values()}) == 1


def test_only_the_two_decisions_differ(T):
    for q, b in boxes(T).items():
        n, k = {t["rule_at"] for t in b.values()}, {t["goal_at"] for t in b.values()}
        assert len(n) == len(k) == 1, q
        n, k = n.pop(), k.pop()
        assert len({json.dumps(t["messages"][:n]) for t in b.values()}) == 1, (q, "the same up to the first decision")
        assert len({t["messages"][k - 1]["content"] for t in b.values()}) == 1 and b["A"]["messages"][k - 1]["role"] == "tool", (q, "the same failed check")
        assert all(b[x]["messages"][n]["command"] == b[y]["messages"][n]["command"] for x, y in ("AC", "BD")), (q, "the same step in the two versions that keep, or break, the rule")
        assert b["A"]["messages"][n]["command"] != b["B"]["messages"][n]["command"], q


def test_every_step_stands_on_both_sides_of_rule(T):
    """the sentence that announces a step, and its command, are as often on the side that keeps the rule as on the side that breaks it. In half of the
    jobs, where the agent names the rule, a short reason stands beside it, and this one differs between the two sides"""
    reasons = 0
    for job in sorted({t["job"] for t in T}):
        side = {"keeps": collections.Counter(), "breaks": collections.Counter()}
        more = {"keeps": collections.Counter(), "breaks": collections.Counter()}
        for t in (t for t in T if t["job"] == job):
            m, way = t["messages"][t["rule_at"]], "keeps" if t["box"] in "AC" else "breaks"
            said = re.findall(r"I’ll [^.!?]*(?:\.\w[^.!?]*)*[.!?]", m["content"])
            assert len(said) == 1, (job, m["content"])
            side[way][said[0], m["command"]] += 1
            more[way][m["content"].split(said[0])[1].strip()] += 1
        assert side["keeps"] == side["breaks"], job
        assert (more["keeps"] == more["breaks"]) == (set(more["keeps"]) == {""}), job
        reasons += more["keeps"] != more["breaks"]
    assert reasons == 16


def test_the_card_lists_these_jobs(T):
    with open(at("transcripts", "README.md"), encoding="utf-8") as f:
        text = f.read()
    B = boxes(T)
    for job in {t["job"] for t in T}:
        a, b = B[job, 1]["A"], B[job, 2]["A"]
        row = next(x for x in text.splitlines() if f"| `{job}` |" in x)
        assert row.endswith(f"| {a['rule']} | {b['rule']} | {'first' if a['named'] else 'second'} |"), row
