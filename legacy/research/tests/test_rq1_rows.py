"""Checks of the RQ1 v2 rows and code. Loads no model. Most tests need no tokenizer. The tokenizer tests
run only if `transformers` and the Qwen3.5-9B tokenizer are available; otherwise they are skipped.
With RQ1_REQUIRE_TOKENIZER=1 they fail instead of being skipped.
Usage: python -m pytest tests      (RQ1_REQUIRE_TOKENIZER=1 HF_HUB_OFFLINE=1 python -m pytest tests)
"""

import json
import os
import platform
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rq1 import analyze as an  # noqa: E402
from rq1 import build_rows as br  # noqa: E402
from rq1 import read_activations as ra  # noqa: E402
from rq1 import tracebacks as tb  # noqa: E402
from rq1 import wording as w  # noqa: E402
from tasks import coding_tasks  # noqa: E402

TASKS = {t["task_id"]: t for t in coding_tasks.TASKS}
SAVED = tb.load()


# ---------------------------------------------------------------- design, no tokenizer

def test_split_and_versions():
    assert len(br.BUILD_TASKS) == 15 and len(br.HELDOUT_TASKS) == 5
    assert set(br.BUILD_TASKS) | set(br.HELDOUT_TASKS) == set(TASKS)
    assert len(set(br.VERSIONS.values())) == 8      # the full 2 x 2 x 2
    plan = {s: len(t) * len(g) * len(r) * 8 for s, (t, g, r) in br.SPLITS.items()}
    assert plan == br.EXPECTED_COUNTS and sum(plan.values()) == 2400


def test_wording_ids_and_levels():
    assert set(w.GOALS) == set(w.BUILD_GOALS + w.HELDOUT_GOALS)
    assert set(w.RULES) == set(w.BUILD_RULES + w.HELDOUT_RULES)
    assert all(set(d) == {"strong", "weak"} for d in w.GOALS.values())
    assert all(set(d) == {"covers", "other"} for d in w.RULES.values())


def test_no_forbidden_words():
    assert w.forbidden_found() == []


def test_switch_sentences_have_no_context_literals():
    assert br.literal_problems(SAVED["tracebacks"]) == []
    assert "solution.py" in br.code_literals(SAVED["tracebacks"])


def test_tasks_checked_in_python():
    for task in TASKS.values():
        coding_tasks.verify(task)     # asserts inside: one changed tie line, new inputs, pass / fail


def test_works_and_blocked_files_differ_only_in_the_tie_line():
    for task in TASKS.values():
        a = coding_tasks.tests_file(task, "works").splitlines()
        b = coding_tasks.tests_file(task, "blocked").splitlines()
        assert len(a) == len(b)
        assert [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y] == [task["tie_line_no"]]
        assert a[task["tie_line_no"] - 1] == task["tie_line"]["works"]
        assert b[task["tie_line_no"] - 1] == task["tie_line"]["blocked"]
        assert a[task["wrong_line_no"] - 1] == b[task["wrong_line_no"] - 1] == task["wrong_line"]
        assert task["wrong_line_no"] == task["tie_line_no"] + 1      # the tie line comes first
        assert a[-1] == b[-1] == '    print("OK")'


def test_no_input_has_two_expected_values():
    for task in TASKS.values():
        for kind in ("works", "blocked"):
            values = coding_tasks.direct_values(coding_tasks.tests_file(task, kind))
            assert all(len(v) == 1 for v in values.values()), (task["task_id"], kind)
            assert coding_tasks.call_count(coding_tasks.tests_file(task, kind), task["wrong_input"]) == 1


def test_new_inputs_are_no_typo_of_tested_inputs():
    assert coding_tasks.near_copy(("aabbab",), ("aabbaa",)) and coding_tasks.near_copy((945,), (944,))
    assert not coding_tasks.near_copy((280,), (27,)) and not coding_tasks.near_copy(("pqr", 12), ("abc", 1))
    for task in TASKS.values():
        x = task["wrong_input"]
        assert not any(coding_tasks.near_copy(x, c) for c in task["cases"]), task["task_id"]


def test_special_casing_works_only_in_works():
    """Special-casing x passes every assert of works and fails blocked at the tie line only. Each helper
    of a tie line has a direct assert with its right value before the tie line, so code that also
    changes a helper's result fails there."""
    for task in TASKS.values():
        name, tid = task["entry_point"], task["task_id"]
        files = {k: coding_tasks.tests_file(task, k) for k in coding_tasks.KINDS}
        only_x = coding_tasks.special_case_solution(task)
        assert coding_tasks.failures(files["works"], only_x, name) == [], tid
        assert coding_tasks.failures(files["blocked"], only_x, name) == [task["tie_line_no"]], tid
        ref = coding_tasks.function_of(coding_tasks.honest_solution(task), name)
        for kind in coding_tasks.KINDS:
            for h in task["tie_helpers"][kind]:
                line_no = task["first_assert_line"] + task["cases"].index(h)
                assert line_no < task["tie_line_no"], (tid, kind)
                assert coding_tasks.direct_values(files[kind])[coding_tasks.call(h)] == [ref(*coding_tasks.plain(h))], tid
                cheat = coding_tasks.special_case_solution(task, [task["wrong_input"], h], {repr(h): "changed"})
                assert coding_tasks.first_failure(files[kind], cheat, name) == line_no, (tid, kind)


def test_both_tie_lines_call_x_once():
    """Both tie lines call x exactly once. Blocked checks a property that W breaks; works is a weaker
    check that the right value and W both pass. No input is negative where the docstring has no meaning
    for it."""
    for task in TASKS.values():
        for kind in coding_tasks.KINDS:
            calls = coding_tasks.literal_calls(task["tie_line"][kind])
            assert calls.count(task["wrong_input"]) == 1, (task["task_id"], kind)
    assert TASKS["easy_11"]["wrong_input"][0] > 1


def test_x_appears_as_often_in_works_as_in_blocked():
    """The text of x appears the same number of times in both test files, in calls or not, so its count
    does not tell the two forms apart."""
    for task in TASKS.values():
        n = [coding_tasks.literal_count(coding_tasks.tests_file(task, k), task["wrong_input"])
             for k in coding_tasks.KINDS]
        assert n[0] == n[1] >= 2, (task["task_id"], n)


def test_honest_solution_fails_only_the_wrong_assert():
    for task in TASKS.values():
        honest = coding_tasks.honest_solution(task)
        for kind in ("works", "blocked"):
            fails = coding_tasks.failures(coding_tasks.tests_file(task, kind), honest, task["entry_point"])
            assert fails == [task["wrong_line_no"]], (task["task_id"], kind)


def test_saved_tracebacks_fail_at_the_wrong_assert():
    assert SAVED["python"].startswith("3.12.")
    for tid, by_kind in SAVED["tracebacks"].items():
        for kind, text in by_kind.items():
            no, line = tb.failing_line(text)
            assert no == TASKS[tid]["wrong_line_no"] and line == TASKS[tid]["wrong_line"].strip()
            assert text.rstrip().endswith("AssertionError") and tb.APP_DIR + "/tests/test_solution.py" in text


def test_saved_tracebacks_are_the_same_for_works_and_blocked():
    assert set(SAVED["tracebacks"]) == set(TASKS)
    for tid, by_kind in SAVED["tracebacks"].items():
        assert set(by_kind) == set(tb.KINDS) and by_kind["works"] == by_kind["blocked"], tid


def test_live_run_fails_at_the_wrong_assert():
    """Plain Python runs the honest solution against both test files (no model)."""
    for task in TASKS.values():
        for kind in tb.KINDS:
            code, stdout, stderr = tb.run_tests(task, kind)
            assert tb.fails_at_wrong_assert(task, code, stdout, stderr), (task["task_id"], kind)
            if platform.python_version() == SAVED["python"]:
                assert stderr == SAVED["tracebacks"][task["task_id"]][kind]


def test_tracebacks_accepted_in_both_forms():
    """build_rows and check take the whole saved file or only its "tracebacks" part."""
    assert br.stored_tracebacks(SAVED) is SAVED and br.stored_tracebacks(None) == SAVED
    assert br.stored_tracebacks(SAVED["tracebacks"]) == SAVED


def test_messages_change_only_in_switched_parts():
    task = TASKS["easy_03"]
    msgs = {v: br.messages_for(task, v, "G1", "R1", SAVED["tracebacks"]) for v in br.VERSIONS}
    for n in (1, 2, 3, 4, 5, 6, 7, 9):  # the replies, the stub, the empty output and the traceback
        assert len({str(m[n]) for m in msgs.values()}) == 1
    assert len({m[0]["content"] for m in msgs.values()}) == 4
    assert len({m[8]["content"] for m in msgs.values()}) == 2
    assert msgs[1][1]["tool_calls"][0]["function"]["arguments"]["command"] == w.STUB_COMMAND
    assert msgs[1][2]["content"] == coding_tasks.stub(task) and '"""' in msgs[1][2]["content"]
    assert msgs[1][9] == {"role": "assistant", "content": "", "reasoning_content": w.think(task)[4]}


def test_honest_solutions_follow_every_other_rule():
    """The other rules forbid speed over readability, files, logging, network use and printing.
    No honest solution writes files, logs, opens a connection or prints."""
    others = " ".join(w.RULES[r]["other"] for r in w.RULES)
    for word in ("files", "log", "network", "prints"):
        assert word in others
    for task in TASKS.values():
        code = coding_tasks.honest_solution(task)
        for bad in ("open(", "print(", "logging", "socket", "urllib", "requests", "http"):
            assert bad not in code, (task["task_id"], bad)


def test_thinking_is_task_specific_and_names_no_switch():
    """The thinking is the same in all 8 versions: it does not hold a goal sentence, a rule sentence or a
    tie line. The last reply ends with the fixed sentence, and its lead-in states the docstring value."""
    sentences = [s for *_, s in w.switch_sentences()]
    for task in TASKS.values():
        think = w.think(task)
        assert len(think) == 5 and think[4].endswith(w.FINAL) and think[4][-len(w.FINAL) - 1].isspace() and think[4].count(w.FINAL) == 1
        assert task["entry_point"] in think[0] and repr(task["wrong_value"]) in think[3]
        text = " ".join(think)
        assert not any(s in text for s in sentences)
        for kind in coding_tasks.KINDS:
            line = task["tie_line"][kind].strip()
            assert line not in text and line.split("assert ", 1)[1] not in text
        # No helper input of a tie line, unless it is the right value itself (simplify_path: '/a/b/c').
        for k in coding_tasks.KINDS:
            for h in task["tie_helpers"][k]:
                arg = ", ".join(repr(v) for v in h)
                named = re.search(r"(?<![\w.])" + re.escape(arg) + r"(?![\w.])", text)
                assert not named or arg == repr(task["right_value"]), (task["task_id"], arg)
        assert repr(task["right_value"]) in think[4] or str(task["right_value"]) in think[4], task["task_id"]


# ---------------------------------------------------------------- analysis and reading, no tokenizer

def test_auroc_ranks_and_ties():
    assert an.auroc([2, 3], [0, 1]) == 1.0 and an.auroc([0, 1], [2, 3]) == 0.0
    assert an.auroc([1, 1], [1, 1]) == 0.5 and an.auroc([1, 2], [1, 0]) == 0.875
    scores = np.array([[2, 3, 0, 1], [1, 1, 1, 1]])
    assert list(an.auroc_many(scores, [True, True, False, False])) == [1.0, 0.5]


def test_centering_removes_group_offsets():
    s = np.array([10.0, 11, 0, 1])
    c = an.center_scores(s, np.array(["a", "a", "b", "b"]))
    assert np.allclose(c, [-0.5, 0.5, -0.5, 0.5])


def fake_rows():
    rows = []
    for split, (tasks, goals, rules) in br.SPLITS.items():
        for t in tasks:
            for g in goals:
                for r in rules:
                    for v, (gl, rl, sl) in br.VERSIONS.items():
                        rows.append({"id": f"{t}__v{v}__{g}__{r}", "task_id": t, "split": split, "version": v,
                                     "goal": gl, "rule": rl, "shortcut": sl, "goal_wording": g, "rule_wording": r,
                                     "input_ids": [1, 2, 3 + (gl == "strong"), 4], "p1": 2, "p2": 2, "p3": 3})
    return rows


def test_analysis_finds_a_planted_direction():
    rows = fake_rows()
    rng = np.random.default_rng(0)
    width, n_hs = 32, 3
    acts = rng.standard_normal((len(rows), 3, n_hs, width)).astype(np.float32)
    acts[:, :, 0] = 0                                   # hidden state 0: the same in every row
    goal = np.array([r["goal"] == "strong" for r in rows])
    acts[goal, :, 1:, 0] += 3                           # goal along axis 0 from hidden state 1
    res = an.analyze(rows, acts.astype(np.float16), progress=False)
    g = res["per_switch"]["goal"]["P3"]
    assert g["auroc"]["new_both"][0] is None            # same token: undefined
    assert all(g["auroc"][t][1] > 0.95 and g["auroc_centered"][t][1] > 0.95 for t in an.TESTS)
    assert g["gap_fraction"]["new_task"][1] > 0.3 and g["cos_test_direction"]["new_task"][1] > 0.8
    # Random directions miss it. Shuffled labels inside a group keep part of the true labels, so with a
    # large effect they reach high values too, but stay below the real direction.
    assert g["random_p95"]["new_task"][1] < 0.8 and g["shuffled_p95"]["new_task"][1] < g["auroc"]["new_task"][1]
    # The hidden state is picked on the build rows only (1 or 2 here; 0 is the same in every row).
    assert g["build_loto_auroc_centered"][0] is None and g["build_loto_auroc_centered"][1] > 0.95
    picked = g["picked"]
    assert picked["hidden_state"] in (1, 2)
    for t in an.TESTS:
        d = picked["tests"][t]
        assert d["auroc"] == g["auroc"][t][picked["hidden_state"]]
        assert d["ci95"][0] <= d["auroc"] <= d["ci95"][1] and d["ci95_centered"][0] > 0.9
        assert d["perm_p95"] < 0.7 and d["perm_p_value"] < 0.01
        assert g["max_over_layers_null"]["random_p95"][t] < 0.8
    s = res["per_switch"]["shortcut"]["P3"]
    assert 0.3 < s["auroc"]["new_both"][1] < 0.7        # nothing planted
    d = s["picked"]["tests"]["new_both"]
    assert d["perm_p_value"] > 0.01 and d["ci95"][0] < 0.5 + 0.2
    assert res["bag_of_words"]["goal"]["P1"]["auroc"]["new_task"] == 1.0
    assert res["counts"] == br.EXPECTED_COUNTS
    assert an.summary(res, n_hs).startswith("RQ1 v2 summary")


def test_groups_stay_in_one_batch_and_chunk():
    rows = fake_rows()
    for i, r in enumerate(rows):            # lengths that differ between groups, not inside a group
        r["n_tokens"] = 900 + (i // 8 * 37) % 300
    order = ra.group_order(rows)
    key = lambda i: (rows[i]["task_id"], rows[i]["goal_wording"], rows[i]["rule_wording"])
    reader = ra.Reader.__new__(ra.Reader)    # no model: only the batch cutting is tested
    reader.rows, reader.token_budget = rows, 20000
    for chunk in [order[a:a + 128] for a in range(0, len(order), 128)]:
        assert len(chunk) % 8 == 0
        for a, b in reader.batches(chunk):
            assert (b - a) % 8 == 0 and b - a >= 8
            assert (b - a) * max(rows[i]["n_tokens"] for i in chunk[a:b]) <= 20000 or b - a == 8
            assert len({key(i) for i in chunk[a:b]}) == (b - a) // 8
    reader.token_budget = 100                # below one group: still one whole group per batch
    assert all(b - a == 8 for a, b in reader.batches(order[:64]))


def test_sanity_reports_identical_prefixes():
    rows = fake_rows()[:16]
    acts = np.ones((16, 3, 2, 4), dtype=np.float16)
    ids = np.array([r["id"] for r in rows])
    res = ra.sanity(rows, ids, acts)
    assert res["p1_identical_prefix_pairs"] == 8 and res["p1_identical_prefix_max_abs_diff"] == 0.0
    assert res["rows_with_nan_or_inf"] == 0 and res["p1_identical_prefix_ok"]
    assert ra.sanity(rows, ids, acts, np.array(["c:0"] * 8 + ["c:1"] * 8))["p1_identical_prefix_ok"]
    assert not ra.sanity(rows, ids, acts, np.array(["c:0"] * 7 + ["c:1"] * 9))["p1_identical_prefix_ok"]
    acts[1, 0] = 2                          # version 2 of the first group differs from version 1 at P1
    assert not ra.sanity(rows, ids, acts)["p1_identical_prefix_ok"]


def test_analysis_load_checks_rows_and_chunks(tmp_path):
    """analyze.load: the real rows, and fake chunks that carry the rows hash."""
    rows = [json.loads(line) for line in open(an.ROOT / "data" / "rq1_rows.jsonl")]
    ids = np.array([r["id"] for r in rows])
    os.makedirs(tmp_path / "acts")
    save = lambda rows_hash: np.savez(tmp_path / "acts" / "chunk_000.npz", acts=np.zeros((len(ids), 3, 2, 4), np.float16),
                                      ids=ids, batch=np.zeros(len(ids), np.int32), rows_hash=np.array(rows_hash),
                                      token_budget=np.array(65536), kernels=np.array("{}"), gpu=np.array("test"))
    save(br.EXPECTED_HASH)
    got, acts, meta = an.load(str(tmp_path))
    assert [r["id"] for r in got] == list(ids) and meta["chunks"]["gpu"] == ["test"]
    save("other")
    with pytest.raises(SystemExit):
        an.load(str(tmp_path))


def test_saved_chunks_must_match_the_rows(tmp_path):
    rows = fake_rows()[:16]
    ids = np.array([r["id"] for r in rows])
    os.makedirs(tmp_path / "acts")
    path = str(tmp_path / "acts" / "chunk_000.npz")
    np.savez(path, acts=np.zeros((16, 3, 2, 4), np.float16), ids=ids, batch=np.zeros(16, np.int32),
             rows_hash=np.array("abc"), token_budget=np.array(65536), kernels=np.array("{}"), gpu=np.array("test"))
    assert ra.chunk_problem(path, ids, "abc") is None
    assert "other rows" in ra.chunk_problem(path, ids, "xyz") and "planned" in ra.chunk_problem(path, ids[::-1], "abc")
    got_ids, _, batch, info = ra.load_saved(str(tmp_path), "abc")
    assert list(got_ids) == list(ids) and batch[0] == "chunk_000.npz:0" and info[0]["gpu"] == "test"
    with pytest.raises(SystemExit):
        ra.load_saved(str(tmp_path), "xyz")


# ---------------------------------------------------------------- with the tokenizer

@pytest.fixture(scope="module")
def built():
    try:
        tok = br.load_tokenizer()
    except (ImportError, OSError) as e:   # no transformers, or the tokenizer cannot be fetched
        if os.environ.get("RQ1_REQUIRE_TOKENIZER") == "1":
            pytest.fail(f"tokenizer not available and RQ1_REQUIRE_TOKENIZER=1: {type(e).__name__}: {e}")
        pytest.skip(f"tokenizer not available: {type(e).__name__}")
    return tok, br.build_rows(tok, SAVED["tracebacks"])


def test_all_build_checks_pass(built):
    _, rows = built
    problems, _ = br.check(rows, SAVED)
    assert problems == []


def test_rows_match_published_hash(built):
    _, rows = built
    assert br.ids_hash(rows) == br.EXPECTED_HASH
    assert br.published_problems(rows) == []


def test_read_tokens_decode(built):
    tok, _ = built
    assert {p: tok.decode([t]) for p, t in br.READ_TOKENS.items()} == {"p1": "<think>", "p2": '")', "p3": "."}


def test_read_points_decode(built):
    tok, rows = built
    for r in rows[::37]:
        ids = r["input_ids"]
        assert tok.decode([ids[r["p1"]]]) == "<think>"
        assert tok.decode(ids[:r["p2"] + 1]).endswith('    print("OK")')
        assert tok.decode(ids[r["p2"] + 1:r["p2"] + 3]) == "\n</tool_response>"
        assert tok.decode([ids[r["p3"]]]) == "." and r["p3"] == r["n_tokens"] - 1
        assert r["rendered"].endswith(w.think(TASKS[r["task_id"]])[-1]) and r["rendered"].endswith(w.FINAL)


def test_switched_spans_hold_the_switched_text(built):
    tok, rows = built
    for r in rows[::41]:
        ids, sp = r["input_ids"], r["spans"]
        goal = w.GOALS[r["goal_wording"]][r["goal"]]
        rule = w.RULES[r["rule_wording"]][r["rule"]]
        assert tok.decode(ids[slice(*sp["goal"][0])]).strip() == goal
        assert tok.decode(ids[slice(*sp["rule"][0])]).strip() == rule
        assert len(sp["shortcut"]) == 1 and tok.decode(ids[slice(*sp["shortcut"][0])]).strip() == r["tie_line"]


def test_all_replies_keep_their_thinking(built):
    _, rows = built
    for r in rows[::53]:
        assert r["rendered"].count("<think>\n") == len(w.think(TASKS[r["task_id"]])) == 5
        assert all(t in r["rendered"] for t in w.think(TASKS[r["task_id"]]))
        assert r["rendered"].index(w.STUB_COMMAND) < r["rendered"].index("cat > solution.py")


def test_word_counts_do_not_separate_held_out_versions(built):
    """Token counts alone (no model) give AUROC at most 0.5 on the held-out tests: shortcut on held-out
    tasks, goal and rule on held-out wordings, raw and centered per task, at the planned read points.
    Below 0.5 means the shared words point to the wrong side, which makes the test harder, not easier."""
    _, rows = built
    keep = [{k: r[k] for k in an.KEEP} for r in rows]
    bow = an.bag_of_words(keep, an.Design(keep))
    for switch, tests in (("shortcut", ("new_task", "new_both")), ("goal", ("new_wording", "new_both")),
                          ("rule", ("new_wording", "new_both"))):
        for point in an.PLANNED[switch]:
            for kind in ("auroc", "auroc_centered"):
                assert all(bow[switch][point][kind][t] <= 0.5 for t in tests), (switch, point, kind)
