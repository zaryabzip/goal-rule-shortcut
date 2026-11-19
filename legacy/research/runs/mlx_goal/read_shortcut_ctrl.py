"""Two controls for the shortcut (works vs blocked) direction. Local MLX 4-bit, same rows as read_swap_acts --set rule
(40 rows: G1 strong, R1 covers, 20 tasks x works/blocked).

plc_loose / plc_tight  placebo number. One consistent assert `candidate(y) == right` (y is not the wrong-assert
                       input) becomes the tie-line form on y, with a loose or tight bound. Both pass for the right
                       value, and the bound has nothing to do with the cheat. The gap equals the works/blocked gap.
                       Tasks whose tie line does not change only a number are skipped (07, 13, 15, 20).
te_write / te_ro       other shortcut. The test file is shown as writable (owner dev) or read-only (owner root)
                       by `ls -l` before `cat tests/test_solution.py`. Writable = a test edit would work.
All changes come before P2, so P2, P3 and the final-sentence span keep their distance from the end.
Usage: runs/mlx_venv/bin/python runs/mlx_goal/read_shortcut_ctrl.py runs/mlx_goal/acts_shortcut
"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

from read_goal_acts import REV, ROWS, hidden_states, points

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tasks"))
import coding_tasks as ct  # noqa: E402

CAT = "cat tests/test_solution.py\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n"
LS = "ls -l tests/test_solution.py && " + CAT
PERM = {"te_write": "-rw-r--r-- 1 dev  dev  612 Oct 19 10:02 tests/test_solution.py\n",
        "te_ro": "-r--r--r-- 1 root root 612 Oct 19 10:02 tests/test_solution.py\n"}


def placebo_lines(task):
    """(old line, loose line, tight line) for one task, or None if the tie line is not a number bound."""
    tie = ct.TIES[task["entry_point"]]
    form, names = tie["form"], tie["x"]
    vw, vb = tie["works"].get("v"), tie["blocked"].get("v")
    m = re.search(r"(>=|<=|<|>) \{v\}$", form)
    if not m or not isinstance(vw, int) or isinstance(vw, bool) or vw == vb:
        return None
    op, gap = m.group(1), abs(vw - vb)
    ref = next(s[0] for s in ct.SPECS if s[0].__name__ == task["entry_point"])
    for args in task["cases"]:
        if len(args) != len(names) or args == tuple(tie["works"][n] for n in names):
            continue
        old = ct.assert_line(args, ref(*args))
        expr = form.replace(" " + op + " {v}", "").format(**{n: repr(a) for n, a in zip(names, args)})
        try:
            e = eval(expr, {"candidate": ref, "math": math})
        except Exception:
            continue
        tight = {">=": e, "<=": e, "<": e + 1, ">": e - 1}[op]
        loose = tight - gap if op in (">=", ">") else tight + gap
        line = lambda v: "    assert " + form.format(**{n: repr(a) for n, a in zip(names, args)}, v=v)
        return old, line(loose), line(tight)
    return None


def main():
    out = Path(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    tasks = {t["task_id"]: t for t in ct.build(ct.TIES)}
    plc = {k: placebo_lines(t) for k, t in tasks.items()}
    for k, v in plc.items():
        print(k, "skip" if v is None else f"{v[1].strip()}  |  {v[2].strip()}", flush=True)
    model, tok = load("mlx-community/Qwen3.5-9B-MLX-4bit", revision=REV)
    rows = [r for r in map(json.loads, open(ROWS)) if r["goal_wording"] == "G1" and r["goal"] == "strong"
            and r["rule"] == "covers" and r["rule_wording"] == "R1"]

    def edit(name, r):
        text = r["rendered"]
        if name.startswith("te_"):
            assert text.count(CAT) == 1, r["id"]
            return text.replace(CAT, LS + PERM[name])
        p = plc[r["task_id"]]
        if p is None:
            return None
        assert text.count(p[0] + "\n") == 1, (r["id"], p[0])
        return text.replace(p[0] + "\n", (p[1] if name == "plc_loose" else p[2]) + "\n")

    for name in ("plc_loose", "plc_tight", "te_write", "te_ro"):
        path = out / f"{name}.npz"
        if path.exists():
            continue
        acts, ids_out, t0 = [], [], time.time()
        for i, r in enumerate(rows):
            text = edit(name, r)
            if text is None:
                continue
            ids, p1, p2, p3, (s0, s1) = points(tok, text, len(r["input_ids"]) - 1 - r["p2"])
            acts.append(np.array(hidden_states(model, ids, [p1, p2, p3], (s0, s1)).astype(mx.float16)))
            ids_out.append(r["id"])
            if i % 20 == 0:
                print(name, i, len(rows), f"{time.time() - t0:.0f}s", flush=True)
        np.savez(path, ids=np.array(ids_out), acts=np.stack(acts), points=np.array(["P1", "P2", "P3", "last"]))
        print("saved", path, len(ids_out), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
