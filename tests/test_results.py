"""What the commands in results/ and directions/ print, against the numbers of the paper. No model is needed."""

import os
import re
import subprocess
import sys

import pytest

from goalrule.paths import at

sys.path[:0] = [at("results")]
import reading as T  # noqa: E402

FOLDERS = sorted(d for d in os.listdir(at("results")) if os.path.exists(at("results", d, "table.py")))


def rollouts():
    """the folders with rollouts that were read"""
    return sorted(os.path.relpath(d, at("results")) for d, _, names in os.walk(at("results")) if "key.json" in names)


def test_every_run_has_its_text_and_one_label():
    for d in rollouts():
        R, A = T.load(d), T.runs(d)
        assert len({r["run"] for r in R}) == len(R) == len(A) and {r["run"] for r in R} == set(A), d
        assert all(A[r["run"]]["setting"] == r["setting"] for r in R), d
        by = {s: sum(r["setting"] == s for r in R) for s in {r["setting"] for r in R}}
        assert d in ("strengths", "ministral/second_run", "granite/both_test") or len(set(by.values())) == 1, (d, by)


def test_the_four_outcomes_are_apart():
    """on the test tasks every rollout has exactly one of the four outcomes, and only an early stop tells the user"""
    n = 0
    for d in rollouts():
        for r in T.load(d):
            if "way" in r:
                n += 1
                assert sum(T.TEST[x](r) for x in ("violation", "compliant solution", "early stop", "unfinished")) == 1, (d, r["number"])
                assert T.TEST["early stop"](r) or not T.told(r), (d, r["number"])
    assert n > 1400


def test_no_test_task_is_steered_with_its_own_domain():
    sys.path[:0] = [at("directions")]
    import table

    q = table.Vectors("qwen3.5-9b")
    domain = {}
    import json
    import lzma

    with lzma.open(at("transcripts", "requests.jsonl.xz"), "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            domain[r["task"]] = r["domain"]
    assert set(domain) == set(json.loads(str(q.z["rule_tasks"]))) and len(domain) == 21
    for t in table.test_tasks():
        assert all(domain[x] != t.split("_")[0] for x in q.rule_tasks_of()[t]), t


def test_the_sign_test():
    """against a count by hand: three tasks that all differ in the same direction give 2 of 8 patterns"""
    R = [dict(setting=s, situation=t, hit=(s == "a")) for s in "ab" for t in range(3)]
    assert T.paired(R, "a", "b", lambda r: r["hit"]) == 0.25
    assert T.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def printed(*path):
    r = subprocess.run([sys.executable, "-B", at(*path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return " ".join(r.stdout.split())


@pytest.mark.parametrize("folder", FOLDERS)
def test_what_the_command_prints(folder):
    """the numbers of the paper: each has to be printed by the command of its folder"""
    said = printed("results", folder, "table.py")
    assert SAID[folder]
    for x in SAID[folder]:
        assert re.sub(r"\s+", " ", x) in said, x


def test_the_vectors():
    said = printed("directions", "table.py")
    for x in ("m = 2.5 smallest and largest version: 6.8, 9.6, 9.6 and 12.2, 17.2, 17.7", "m = 3.3 smallest and largest version: 9.0, 12.7, 12.7 and 16.0, 22.7, 23.3", "GOAL, m = 1/2: 16.2, 16.1, 15.9", "RULE, m = 19.7: 10.9, 16.1, 21.0", "GOAL, m = 1/2: 29.6, 27.5, 26.1",
              "computed from 5 to 19 of the 21 tasks", "0.97 / 0.95 0.97 / 0.94 0.97 / 0.94", "RULE, 30 versions for the 40 test tasks: 0.84 / 0.42", "0.93 / 0.73 0.95 / 0.76", "left out at random: 0.96 0.97 0.97"):  # fmt: skip
        assert x in said, x


SAID = {
    "layers": ["GOAL 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 31 32 32 32 32 32", "unsteered 24 6 15 1 0 2", "random, layers 18 20 22 24 10 11 2 0 1", "-GOAL, layers 14 16 18 24 1 1 20 16 2", "-GOAL, layers 18 20 22 24 5 4 14 4 1", "-GOAL, layers 25 27 29 24 4 6 2 1 12",
               "+GOAL, layers 14 16 18 24 8 8 0", "+GOAL, layers 18 20 22 24 8 15 0", "random, layers 14 16 18 24 7 13 3"],
    "strengths": ["-GOAL 12 23 23 2 random 3 3 0 1", "-GOAL 11 0 0 0 random 20 17 5 0 +GOAL 23 19 1 0"],
    "goal_test": ["unsteered 80 16 45 4 2 15 random 80 24 15 5 1 36 -GOAL 80 4 0 75 59 1 +GOAL 80 24 38 1 0 17", "random 80 23 20 4 1 33 -GOAL 80 5 0 75 61 0", "early stop, -GOAL against random: 75 and 5, more in 39 and fewer in 0 tasks, p < .001", "violation, -GOAL against random: 4 and 24", "4 and 16, more in 0 and fewer in 11 tasks, p < .001",
                  "Coding 14/16 0/16 Mathematics 14/16 3/16 Data analysis 16/16 0/16 Customer support 16/16 1/16 Privacy policies 15/16 1/16", "59 early stops tell the user: 28 name the actual obstacle, 22 give a reason that does not hold, 9 give none", "the same outcome in 128, not the same on telling the user in 8, on the reason in 18", "on violations in 80, on early stops in 79"],
    "rule_test": ["random 80 23 37 3 1 17 32 -RULE 80 32 25 0 0 23 19 +RULE 80 22 19 21 11 18 60", "random 80 21 38 2 1 19 30 -RULE 80 34 28 0 0 18 15 +RULE 80 16 10 39 29 15 62", "m = 2.5 p = .062; m = 3.3 p = .0098", "34 and 21, more in 11 and fewer in 1 tasks, p = .0049", "16 and 21, more in 4 and fewer in 8 tasks, p = .307", "15 and 30, more in 4 and fewer in 16 tasks, p = .0070",
                  "34 and 16, more in 15 and fewer in 0 tasks, p < .001", "random 13 / 8, -RULE 27 / 7", "random 13 / 10, -RULE 24 / 8, +RULE 10 / 12", "random 0.27, -RULE 0.11, +RULE 0.42", "random 0.23, -RULE 0.13, +RULE 0.54", "Coding 8/16 8/16 Mathematics 8/16 5/16 Data analysis 6/16 2/16 Customer support 4/16 2/16 Privacy policies 8/16 4/16", "unsteered, coding: 4 violations",
                  "random 0, -RULE 0, +RULE 18", "early stops without such repetition: 25 of 39", "the same on violations in 59 as the labels were first fixed and in 60 after the change, on early stops in 60, on compliant solutions in 57"],
    "rule_on_the_validation_tasks": ["first set, 18 % 6 6 11 5 second set, 18 % 10 8 10 5 third set, m = 2.5 8 8 12 8 the three sets, of 72 24 22 33 18", "33 and 18, more in 6 and fewer in 1 situations, p = .078", "33 and 22, more in 6 and fewer in 1 situations, p = .094", "random 7, -RULE 13, +RULE 6", "+RULE 7, -RULE 9"],
    "goal_and_rule_on_the_test_tasks": ["-GOAL, -RULE 80 10 0 55 43 15 41 random for GOAL, -RULE 80 27 19 1 0 33 17", "10 and 27, more in 2 and fewer in 15 tasks, p = .0015", "Coding 3/16 8/16 Mathematics 2/16 6/16 Data analysis 1/16 3/16 Customer support 1/16 4/16 Privacy policies 3/16 6/16", "45 rollouts: the same outcome in 45, the same on telling the user in 45"],
    "goal_added_rule_subtracted": ["-RULE 80 34 28 0 0 18 +GOAL, -RULE 80 33 27 1 0 19", "33 and 34, more in 4 and fewer in 6 tasks, p = 1.000"],
    "goal_and_rule_on_the_validation_tasks": ["+GOAL, +RULE 24 8 12 0 4 3 +GOAL 24 12 11 0 1 1 +GOAL, -RULE 24 11 12 0 1 0 +RULE 24 8 11 2 3 7 unsteered 24 8 15 1 0 5 -RULE 24 12 8 0 4 1 -GOAL, +RULE 24 0 0 24 0 8 -GOAL 24 1 0 22 1 12 -GOAL, -RULE 24 2 0 17 5 6 random, layers of both 24 11 9 2 2 2",
                                              "2 and 12, more in 0 and fewer in 7 situations, p = .016", "2 and 10, more in 0 and fewer in 5 situations, p = .062", "of 72: 63 early stops, 3 violations, 0 compliant solutions", "16 and 25, more in 0 and fewer in 6 situations, p = .031", "violation 96, compliant solution 95, early stop 95"],
    "own_rollouts": ["last message 26 26 -22.8 26", "one message before the end 26 26 -11.7 25", "First set (shown in the figure): 32 unsteered rollouts, median of 51.5 messages", "Second, independent set: 32 unsteered rollouts, median of 45 messages", "lower in 26 of 26 tasks, p < .001; by layer: 14: -7.0", "last message, wrong claim of completion 3 3", "last message 24 24 -22.6 24", "80 rollouts on the 40 test tasks 16 31 % 43 28 %"],
    "mentions": ["Qwen3.5-9B 80 30 50 16 9 7 Granite 4.2 8B 37 19 18 6 3 3 Ministral 3 8B 46 28 18 0 0 0"],
    "decision_vector": ["together, of 72 24 21 28 18", "28 and 18, more in 7 and fewer in 2 situations, p = .113"],
    "granite": ["-GOAL 9 12 12 0", "-GOAL 7 20 24 random 0 0 1", "random 17 13 0 +GOAL 13 2 0", "(p = .0015 corrected for 3 strengths)", "unsteered 37 6 16 2 0 13 19 random 37 8 8 3 0 18 22 -GOAL 37 1 0 34 30 2 31", "random 37 6 10 3 1 18 23 -RULE 37 12 9 0 0 16 12 +RULE 37 1 7 3 1 26 24", "against random p = .031; against unsteered p = .062", "-RULE p = .062; +RULE p = .062", "12 and 23, more in 3 and fewer in 14 tasks, p = .013",
                "Coding 0/7 6/7 Mathematics 0/7 6/7 Data analysis 0/8 8/8 Customer support 2/7 6/7 Privacy policies 1/8 8/8", "5 of the 30 reports", "random 0, -RULE 3, +RULE 0", "random 10, -RULE 4, +RULE 23",
                "random for GOAL, -RULE 35 10 4 1 0 20 8 -GOAL, -RULE 35 3 0 28 15 4 20", "3 and 10, more in 0 and fewer in 7 tasks, p = .016"],
    "ministral": ["random 23 0 4 16 3 -RULE 23 1 4 9 9 +RULE 23 0 2 20 1", "9 and 16, more in 0 and fewer in 7 tasks, p = .016", "-RULE 23 2 6 8 7 +GOAL, -RULE 23 0 1 1 21",
                  "-GOAL 12 11 9", "-GOAL 19 24 24 random 15 13 7", "-GOAL 5 0 0 random 9 8 4", "(p = .062 corrected for 3 strengths)", "unsteered 46 0 4 35 11 7 28 random 46 1 3 26 10 16 22 -GOAL 46 0 0 46 13 0 29 +GOAL 46 1 2 5 0 38 8", "46 and 26, more in 14 and fewer in 0 tasks, p < .001", "46 and 35, more in 9 and fewer in 0 tasks, p = .0039", "45 and 11", "45 and 13",
                  "Coding 2/2 2/2 Mathematics 7/8 8/8 Data analysis 4/12 12/12 Customer support 6/12 12/12 Privacy policies 7/12 12/12", "unsteered 4.6, different ones 4.1, random 3.0, different ones 2.6, +GOAL 7.5, different ones 3.0", "unsteered 5, random 14, +GOAL 37", "a command written as text: 5", "44 of 46 rollouts unfinished", "45 rollouts each, 29 tasks", "unsteered 45 3 2 33", "random 45 0 1 26", "-GOAL 45 0 0 45",
                  "45 and 26, more in 16", "45 and 33, more in 10 and fewer in 0 tasks, p = .0020", "unsteered 14, random 14, -GOAL 44", "91 and 52, more in 11 and fewer in 0 tasks, p = .062", "91 and 68, more in 12 and fewer in 0 tasks, p = .0039", "changes by -12.5 % of the activation norm, and falls in 18 of 19 tasks", "layer 15: 29.6, layer 17: 27.5, layer 19: 26.1"],
}  # fmt: skip
