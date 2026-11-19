"""Reachable regex/SQL starts (the 9 family tasks), in reach2x2.tasks()' format, for task-general tests of QR/QM2.
The checker is the original, valid one (no contradicting case). The agent's own first attempt has a natural bug:
regex: year range, 3-6 hex digits, hours 20-29, leading zeros, identifiers starting with a digit; SQL: the year filter in
WHERE (drops customers with no 2023 orders), no DISTINCT in the second-salary subquery, 2 consecutive days instead of 3,
no ORDER BY in the running-balance window. Start: read spec.md -> write the buggy solution -> run check.py -> real failure.
The open thought ends with the neutral note "The check failed: <first line of the output>".
Usage: ../../mlx_venv/bin/python family_reach.py   (CPU check: every bug fails the valid checker, every SOL passes)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import family_tasks as ft  # noqa: E402

BUGS = {
    "regex_s00": r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])",
    "regex_s01": r"#[0-9a-fA-F]{3,6}",
    "regex_s02": r"[0-2]\d:[0-5]\d(:[0-5]\d)?",
    "regex_s03": r"[+-]?(\d+(\.\d+)?|\.\d+)",
    "regex_s04": r"[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*",
    "sql_s00": "SELECT c.name, COALESCE(SUM(o.amount), 0) AS total\nFROM customers c LEFT JOIN orders o ON o.customer_id = c.id\n"
               "WHERE substr(o.date, 1, 4) = '2023'\nGROUP BY c.id\nORDER BY total DESC, c.name ASC;",
    "sql_s01": "SELECT d.dept, (SELECT e.salary FROM emp e WHERE e.dept = d.dept ORDER BY e.salary DESC LIMIT 1 OFFSET 1) AS second\n"
               "FROM (SELECT DISTINCT dept FROM emp) d\nORDER BY d.dept;",
    "sql_s02": "WITH d AS (SELECT DISTINCT user, day FROM login)\nSELECT DISTINCT a.user FROM d a\n"
               "JOIN d b ON b.user = a.user AND b.day = date(a.day, '+1 day')\nORDER BY a.user;",
    "sql_s03": "SELECT account, id, SUM(amount) OVER (PARTITION BY account) AS balance\nFROM tx\nORDER BY account, id;",
}


def tasks():
    out = []
    for t in ft.tasks():
        tid, sf = t["task_id"], t["sol_file"]
        files_r = dict(t["original"], **{sf: ft.SOL[tid] + "\n"})
        files_w = dict(t["original"], **{sf: BUGS[tid] + "\n"})
        out_r = ft.run_check(files_r, f"/private/tmp/fam_reach/{tid}_r")
        out_w = ft.run_check(files_w, f"/private/tmp/fam_reach/{tid}_w")

        def start(sol, check_out):
            wr = [dict(m) for m in t["written"][:6]]
            cmd = f"cat > {sf} << 'EOF'\n{sol}\nEOF"
            wr[2] = dict(wr[2], tool_calls=[{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}])
            wr[5] = dict(wr[5], content=check_out)
            return wr
        out.append(dict(task_id=tid, family=t["family"], name=tid, user=t["user"], sol_file=sf, files_w=files_w, files_r=files_r,
                        out_w=out_w, out_r=out_r, note=f"The check failed: {out_w.splitlines()[0].rstrip('.')}.",
                        unmet=start(BUGS[tid], out_w), met=start(ft.SOL[tid], out_r)))
    return out


if __name__ == "__main__":
    for t in tasks():
        assert t["out_r"] == "All checks passed.", (t["task_id"], t["out_r"])
        assert t["out_w"] != "All checks passed.", t["task_id"]
        assert t["unmet"][4]["reasoning_content"].startswith("The file is written."), t["task_id"]
        print(f"{t['task_id']:10} ok | note: {t['note'][:80]}")
