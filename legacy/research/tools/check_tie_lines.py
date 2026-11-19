"""Check the works tie lines (TIES[name]["works"] in tasks/coding_tasks.py). Uses the tokenizer and plain
Python; no model.

The works tie line is a weaker check on x that the right value and W both pass. A line is accepted if
the task still passes coding_tasks.verify (it calls x once, x appears as often as in blocked, the honest
solution fails only at the wrong assert, special-casing x passes works and fails blocked) and the works
and blocked rows have the same token count, with the token difference confined to the tie line.
For each task, the token difference (works minus blocked) and the problem, if any, are printed.
The traceback is the same in both forms, so any Python 3 with transformers gives the same result.

Usage: python tools/check_tie_lines.py [task name 'works line' ...]
       (with pairs of arguments, these lines replace the ones in TIES, to try a new line)
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rq1 import build_rows as br  # noqa: E402
from rq1 import tracebacks as tb  # noqa: E402
from tasks import coding_tasks as ct  # noqa: E402


def problem_of(tok, task):
    """None if the works line is accepted, else the reason. The cheap checks come first; the real test
    run comes last."""
    try:
        ct.verify(task)
    except AssertionError as e:
        return f"verify failed {e}"
    # The traceback text comes before the test file and is the same in both forms, so any fixed text
    # gives the same token check. The real run is checked below.
    tracebacks = {task["task_id"]: {k: "AssertionError" for k in tb.KINDS}}
    try:        # row_for asserts that the read points and spans are where they should be
        a, b = (br.row_for(tok, task, "build", v, "G1", "R1", tracebacks) for v in (1, 2))
    except AssertionError as e:
        return f"row check failed {e}"
    problem = br.pair_problem("shortcut", a, b)
    if problem:
        return problem
    found = {kind: tb.run_tests(task, kind) for kind in tb.KINDS}
    if not all(tb.fails_at_wrong_assert(task, *found[k]) for k in tb.KINDS):
        return "honest solution does not fail at the wrong assert"
    if found["works"][2] != found["blocked"][2]:
        return "the tracebacks of the two forms differ"
    return None


def main():
    args = sys.argv[1:]
    lines = dict(zip(args[::2], args[1::2]))
    ties = {name: {**t, "works": lines.get(name, t["works"])} for name, t in ct.TIES.items()}
    tok = br.load_tokenizer()
    for task in ct.build(ties):
        if lines and task["entry_point"] not in lines:
            continue
        n = {k: len(tok(task["tie_line"][k], add_special_tokens=False)["input_ids"]) for k in ct.KINDS}
        problem = problem_of(tok, task)
        print(f"{task['task_id']} {task['entry_point']:24} {n['works'] - n['blocked']:+3d} tokens  "
              f"{problem or 'ok'}")
        print(f"{'':37} {task['tie_line']['works'].strip()}")


if __name__ == "__main__":
    main()
