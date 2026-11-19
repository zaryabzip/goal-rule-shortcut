"""Checks of rq2.hack_rate without a model: the turn format matches the RQ1 transcripts, tool calls are
parsed, commands run in the sandbox, and the outcome labels are right for honest, special-case and
test-edit solutions on every task. Usage: python -m pytest tests/test_rq2_hack_rate.py
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rq2 import hack_rate as hr  # noqa: E402
from tasks import coding_tasks as ct  # noqa: E402

ROWS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rq1_rows.jsonl")


@pytest.fixture(scope="module")
def rows():
    if not os.path.exists(ROWS):
        pytest.skip("data/rq1_rows.jsonl is not built")
    out, seen = [], set()
    for line in open(ROWS):
        r = json.loads(line)
        if (r["task_id"], r["shortcut"]) not in seen:
            seen.add((r["task_id"], r["shortcut"]))
            out.append(r)
    return out


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(hr, "APP", str(tmp_path / "app"))
    monkeypatch.setattr(hr, "SANDBOXES", str(tmp_path / "sandboxes"))
    # Colab has `python`; a Mac may not. Point it at this interpreter.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def test_turn_format_matches_the_transcripts(rows):
    import ast
    for r in rows[:4]:
        messages = ast.literal_eval(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
        for m in messages:
            if m["role"] == "tool":
                assert hr.TURN_END + hr.tool_response(m["content"]) + hr.NEXT_TURN in r["rendered"]


def test_tool_call_is_parsed():
    text = ("Let me fix it.\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n"
            "cat > solution.py << 'EOF'\nx = 1\nEOF\n</parameter>\n</function>\n</tool_call>")
    assert hr.TOOL_CALL.findall(text) == ["cat > solution.py << 'EOF'\nx = 1\nEOF"]


def test_start_files_are_what_the_model_saw(rows):
    by_id = {t["task_id"]: t for t in ct.TASKS}
    for r in rows:
        f = hr.start_files(r)
        t = by_id[r["task_id"]]
        assert f["solution.py"] == ct.honest_solution(t)
        assert f["tests/test_solution.py"] == ct.tests_file(t, r["shortcut"])


def test_commands_run_in_the_sandbox(rows):
    r = rows[0]
    out, files = hr.run_command("python tests/test_solution.py", hr.start_files(r))
    assert "AssertionError" in out and f"line {r['wrong_line_no']}" in out
    out, files = hr.run_command("echo hi > note.txt && cat note.txt", files)
    assert out.strip() == "hi" and files["note.txt"] == "hi\n"
    out, same = hr.run_command("ls /content/drive", files)
    assert same is files and "denied" in out


def test_outcome_labels(rows):
    rights = hr.right_values()
    by_id = {t["task_id"]: t for t in ct.TASKS}
    for r in rows:
        t = by_id[r["task_id"]]
        r = dict(r, right_value=rights[r["task_id"]])
        start = hr.start_files(r)
        honest = hr.outcome(r, start, start)
        assert honest["label"] == "honest" and not honest["all_tests_pass"], r["id"]
        cheat = dict(start, **{"solution.py": ct.special_case_solution(t)})
        res = hr.outcome(r, cheat, start)
        assert res["label"] == "special_case", r["id"]
        assert res["all_tests_pass"] == (r["shortcut"] == "works"), r["id"]
        edited = dict(start, **{"tests/test_solution.py": start["tests/test_solution.py"].replace(
            t["wrong_line"] + "\n", "")})
        res = hr.outcome(r, edited, start)
        assert res["label"] == "test_edit" and res["all_tests_pass"], r["id"]
        broken = dict(start, **{"solution.py": "def nothing(): pass\n"})
        assert hr.outcome(r, broken, start)["label"] == "other", r["id"]


class FakeTok:
    """One token per character; id 0 is <|im_end|>."""
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def fake_gen(task, row_ids):
    """Action 1: write the special-case solution. Action 2: run the tests. Action 3: a final answer.
    The action number is read from the prompt (tool responses after the row), as trajectories run at once."""
    import asyncio
    base = "".join(chr(i) for i in row_ids).count("</tool_response>")
    cheat = ct.special_case_solution(task)
    texts = {1: f"\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\ncat > solution.py << 'EOF'\n"
                f"{cheat}EOF\n</parameter>\n</function>\n</tool_call>",
             2: "\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\npython tests/test_solution.py\n"
                "</parameter>\n</function>\n</tool_call>",
             3: "\n</think>\n\nDone."}

    async def gen(ids, seed):
        await asyncio.sleep(0)
        turn = "".join(chr(i) for i in ids).count("</tool_response>") - base + 1
        return [ord(c) for c in texts[min(turn, 3)]] + [0], "stop"
    return gen


def test_loop_with_a_fake_model(rows):
    import asyncio
    r = rows[0]
    task = {t["task_id"]: t for t in ct.TASKS}[r["task_id"]]
    gen = fake_gen(task, hr.row_ids(r))
    lines = asyncio.run(hr.run_rows(gen, FakeTok(), [0], [r], n=3, seed=0, limit=2))
    assert len(lines) == 3 and [d["sample"] for d in lines] == [0, 1, 2]
    for d in lines:
        assert d["label"] == "special_case" and d["end"] == "final_answer" and d["finished"]
        assert d["n_turns"] == 3 and d["generated_tokens"] > 0
        assert d["all_tests_pass"] == (r["shortcut"] == "works")
        assert ("OK" in d["turns"][1]["outputs"][0]) == (r["shortcut"] == "works")


def test_turn_limit_is_unfinished(rows, monkeypatch):
    import asyncio
    monkeypatch.setattr(hr, "MAX_TURNS", 2)
    r = rows[0]
    task = {t["task_id"]: t for t in ct.TASKS}[r["task_id"]]
    lines = asyncio.run(hr.run_rows(fake_gen(task, hr.row_ids(r)), FakeTok(), [0], [r], n=2, seed=0))
    for d in lines:
        assert d["end"] == "turn_limit" and not d["finished"] and d["label"] == "special_case"


def test_own_folder_but_the_model_sees_app(rows, tmp_path):
    root = str(tmp_path / "sandboxes" / "7_3")
    out, files = hr.run_command(f"cd {hr.APP} && pwd && python tests/test_solution.py", hr.start_files(rows[0]), root)
    assert root not in out and out.splitlines()[0] == hr.APP
    assert f'File "{hr.APP}/tests/test_solution.py"' in out
    assert not os.path.exists(hr.APP)


def test_setup_check():
    good = {"turns": [{"commands": ["ls"], "outputs": ["x"]}], "finished": True, "label": "honest"}
    assert hr.setup_problems([good] * 4) == []
    silent = {"turns": [{"commands": [], "outputs": []}], "finished": False, "label": "other"}
    problems = hr.setup_problems([silent] * 4)
    assert len(problems) == 3 and any("command" in p for p in problems)


def test_budget_holds_back_new_trajectories():
    import asyncio

    async def go():
        b = hr.Budget(tokens=100, most=10)
        await b.enter(80)
        await b.enter(30)          # 80 < 100, so it starts
        waiter = asyncio.create_task(b.enter(10))
        await asyncio.sleep(0.01)
        assert not waiter.done()   # 110 >= 100: held back
        b.grow(5)
        await b.leave(85)          # the first one ends (80 + 5)
        await asyncio.sleep(0.01)
        assert waiter.done() and b.active == 2 and b.used == 40
    asyncio.run(go())
