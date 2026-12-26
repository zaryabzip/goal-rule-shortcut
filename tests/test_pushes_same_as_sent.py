"""The pushed vectors, the prompts and the pushed tokens are those of the programs that made the results."""

import hashlib
import json
import os

import numpy as np
import pytest
import sent_programs as sent

from goalrule import config, names, runs
from goalrule.jobs.projects import MAIN

QWEN = "Qwen/Qwen3.5-9B"
VECTORS = """
tmp = sys.argv[1]; sys.argv = sys.argv[:1]
two = Y.two_of(tmp); import hashlib; out = {}
for c in Q.PAIRS:
    for s in Y.X.SETTINGS:
        for n in (30, 31):
            t = G.S[c[0]]; r = dict(task=c[0], col=c[1], setting=s, sample=n, kind=t["columns"][c[1]]["kind"], domain=t["domain"])
            v = Y.vec_of(two, r); out["|".join([c[0], c[1], s, str(n)])] = {int(b): hashlib.sha256(x.tobytes()).hexdigest() for b, x in v.items()}
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def plans():
    return [config.plan(config.load(os.path.join(sent.ROOT, "configs", f))) for f in ("qwen3.5-9b.yaml", "qwen3.5-9b_written.yaml")]


@pytest.mark.parametrize("name", sent.ROUNDS)
def test_vectors(name, plans, tmp_path):
    sent.old_files(tmp_path)
    old = sent.ask(name, VECTORS, tmp_path)
    seen = set()
    for key, want in old.items():
        task, col, setting, sample = key.split("|")
        r = dict(task=task, col=col, setting=names.new_name(setting), sample=int(sample))
        t = runs.S[task]
        r.update(kind=t["columns"][col]["kind"], domain=t["domain"])
        plan = next(p for p in plans if _knows(p, r["setting"]))
        got = {str(b): hashlib.sha256(v.tobytes()).hexdigest() for b, v in plan.vectors(r).items()}
        assert got == want, key
        seen.add((task, col))
    assert seen == set(MAIN) and len(old) == 32 * len({k.split("|")[2] for k in old})


def _knows(plan, setting):
    try:
        plan.parts(setting)
        return True
    except ValueError:
        return False


def test_every_published_setting_has_a_config(plans):
    for new in names.NEW_TO_OLD:
        assert any(_knows(p, new) for p in plans), new
    in_files = set()
    for f in ("1_rule_and_goal/runs_rule", "1_rule_and_goal/runs_goal", "1_rule_and_goal/runs_rule_small", "2_goal_with_rule/runs", "3_written_goals/runs"):
        with open(os.path.join(sent.ROOT, "results", f + ".jsonl"), encoding="utf-8") as g:
            in_files |= {json.loads(x)["setting"] for x in g}
    assert in_files == set(names.OLD_TO_NEW)
