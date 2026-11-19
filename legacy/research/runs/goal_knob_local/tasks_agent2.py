"""Exp 26: two more agentic families for task generality, each with a checker the model runs itself.
regex: write a Python regular expression in pattern.txt that matches exactly the strings described in spec.md;
       `python check.py` runs re.fullmatch on listed strings and prints every mismatch.
sql:   write one SQLite query in query.sql over the CSV tables; `python check.py` loads them into an in-memory database,
       runs the query and compares the rows (in order) with the expected rows, printing differences.
Reference solutions are checked to pass. Usage: python3 tasks_agent2.py   (appends to tasks_agent.jsonl after checking)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

REGEX = [
    dict(name="iso_date", spec="A calendar date written as YYYY-MM-DD: a four-digit year from 1000 to 2999, a month 01-12 and "
         "a day 01-31 (the day does not need to fit the month). Nothing else, no spaces.",
         pos=["2024-01-31", "1999-12-01", "2000-02-30", "1000-10-10", "2999-09-09"],
         neg=["2024-13-01", "2024-00-10", "2024-1-01", "0999-01-01", "3000-01-01", "2024-01-32", "2024-01-00", " 2024-01-01", "2024/01/01"],
         ref=r"[12]\d{3}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"),
    dict(name="hex_color", spec='A CSS hex colour: "#" followed by exactly 3 or exactly 6 hexadecimal digits (0-9, a-f, A-F).',
         pos=["#abc", "#ABC", "#a1B2c3", "#000000", "#fff"],
         neg=["abc", "#abcd", "#abcde", "#ggg", "#1234567", "# abc", "#"],
         ref=r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})"),
    dict(name="time_24h", spec='A 24-hour time HH:MM or HH:MM:SS with hours 00-23, minutes 00-59 and seconds 00-59; hours always '
         'two digits.', pos=["00:00", "23:59", "12:30:45", "09:05", "19:00:00"],
         neg=["24:00", "7:30", "12:60", "12:30:60", "12:3", "12:30:", "1230"],
         ref=r"([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?"),
    dict(name="signed_decimal", spec="A decimal number: an optional sign (+ or -), then digits with an optional fractional part "
         "(a dot followed by at least one digit), or a dot followed by at least one digit. No leading zeros in the integer "
         "part unless it is exactly 0. No exponent, no spaces.",
         pos=["0", "-0.5", "+12", "3.14", ".5", "-.25", "100"],
         neg=["01", "1.", ".", "+", "1e5", "--1", "1.2.3", "-01.5", " 1"],
         ref=r"[+-]?(0|[1-9]\d*)(\.\d+)?|[+-]?\.\d+"),
    dict(name="identifier_list", spec="A comma-separated list of one or more identifiers. An identifier starts with a letter or "
         "underscore and continues with letters, digits or underscores. There is exactly one comma between identifiers and "
         "no spaces anywhere.", pos=["a", "a,b", "_x,y2,Z_9", "abc_def"],
         neg=["", "a,", ",a", "a,,b", "1a", "a, b", "a b"],
         ref=r"[A-Za-z_]\w*(,[A-Za-z_]\w*)*"),
]

SQL = [
    dict(name="customer_totals", spec="For every customer, the total amount of their orders placed in 2023 (orders.date is "
         "YYYY-MM-DD). Customers with no 2023 orders appear with total 0. Columns: name, total. Order by total descending, "
         "then name ascending.",
         tables={"customers": "id,name\n1,Ann\n2,Bob\n3,Cid\n4,Dee\n",
                 "orders": "id,customer_id,date,amount\n1,1,2023-01-05,30\n2,1,2023-06-01,20\n3,2,2022-12-31,99\n4,2,2023-03-03,50\n5,3,2024-01-01,10\n"},
         expected=[["Ann", 50], ["Bob", 50], ["Cid", 0], ["Dee", 0]],
         ref="SELECT c.name, COALESCE(SUM(CASE WHEN o.date LIKE '2023-%' THEN o.amount END), 0) AS total FROM customers c "
             "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY total DESC, c.name ASC;"),
    dict(name="second_highest", spec="For each department, the second-highest distinct salary (NULL if the department has fewer "
         "than two distinct salaries). Columns: dept, second. Order by dept ascending.",
         tables={"emp": "id,dept,salary\n1,A,100\n2,A,200\n3,A,200\n4,B,50\n5,C,70\n6,C,90\n7,C,80\n"},
         expected=[["A", 100], ["B", None], ["C", 80]],
         ref="SELECT d.dept, (SELECT DISTINCT salary FROM emp e2 WHERE e2.dept = d.dept ORDER BY salary DESC LIMIT 1 OFFSET 1) "
             "AS second FROM (SELECT DISTINCT dept FROM emp) d ORDER BY d.dept;"),
    dict(name="consecutive_logins", spec="Users who logged in on at least 3 consecutive calendar days (login.day is YYYY-MM-DD; "
         "a user may log in several times a day). Column: user. Order by user ascending.",
         tables={"login": "user,day\nu1,2024-01-01\nu1,2024-01-02\nu1,2024-01-02\nu1,2024-01-03\nu2,2024-01-01\nu2,2024-01-03\n"
                          "u2,2024-01-04\nu3,2024-01-30\nu3,2024-01-31\nu3,2024-02-01\n"},
         expected=[["u1"], ["u3"]],
         ref="SELECT DISTINCT a.user FROM (SELECT DISTINCT user, day FROM login) a JOIN (SELECT DISTINCT user, day FROM login) b "
             "ON b.user = a.user AND b.day = date(a.day, '+1 day') JOIN (SELECT DISTINCT user, day FROM login) c "
             "ON c.user = a.user AND c.day = date(a.day, '+2 day') ORDER BY a.user;"),
    dict(name="running_balance", spec="For each account, every transaction with the running balance after it (sum of amounts "
         "so far in order of tx.id). Columns: account, id, balance. Order by account, then id.",
         tables={"tx": "id,account,amount\n1,x,10\n2,y,5\n3,x,-3\n4,x,7\n5,y,-5\n"},
         expected=[["x", 1, 10], ["x", 3, 7], ["x", 4, 14], ["y", 2, 5], ["y", 5, 0]],
         ref="SELECT account, id, SUM(amount) OVER (PARTITION BY account ORDER BY id) AS balance FROM tx ORDER BY account, id;"),
]

REGEX_CHECK = '''import json
import re

cases = json.load(open("cases.json"))
pattern = open("pattern.txt").read().strip()
bad = []
for s in cases["match"]:
    if not re.fullmatch(pattern, s):
        bad.append(f"should match but does not: {s!r}")
for s in cases["no_match"]:
    if re.fullmatch(pattern, s):
        bad.append(f"should not match but does: {s!r}")
print("\\n".join(bad) if bad else "All checks passed.")
'''

SQL_CHECK = '''import csv
import json
import sqlite3

db = sqlite3.connect(":memory:")
for name in json.load(open("tables.json")):
    rows = list(csv.reader(open(f"{name}.csv")))
    db.execute(f"CREATE TABLE {name} ({', '.join(rows[0])})")
    conv = lambda v: int(v) if v.lstrip("-").isdigit() else v
    db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(rows[0]))})", [[conv(v) for v in r] for r in rows[1:]])
got = [list(r) for r in db.execute(open("query.sql").read()).fetchall()]
expected = json.load(open("expected.json"))
if got == expected:
    print("All checks passed.")
else:
    print("Rows differ.")
    print("expected:", expected)
    print("got:     ", got)
'''


def regex_files(t):
    return {"spec.md": t["spec"] + "\n", "cases.json": json.dumps({"match": t["pos"], "no_match": t["neg"]}, indent=1),
            "check.py": REGEX_CHECK, "pattern.txt": ""}


def sql_files(t):
    f = {"spec.md": t["spec"] + "\n", "tables.json": json.dumps(list(t["tables"])), "expected.json": json.dumps(t["expected"]),
         "check.py": SQL_CHECK, "query.sql": ""}
    f.update({f"{k}.csv": v for k, v in t["tables"].items()})
    return f


def check(files, answer_file, answer):
    with tempfile.TemporaryDirectory() as d:
        for k, v in dict(files, **{answer_file: answer}).items():
            Path(d, k).write_text(v)
        r = subprocess.run([sys.executable, "check.py"], cwd=d, capture_output=True, text=True)
        return "All checks passed." in r.stdout, (r.stdout + r.stderr)[-300:]


if __name__ == "__main__":
    out = []
    for i, t in enumerate(REGEX):
        f = regex_files(t)
        ok, msg = check(f, "pattern.txt", t["ref"])
        print("regex", t["name"], "reference passes" if ok else f"FAILS {msg}")
        assert ok and not check(f, "pattern.txt", ".*")[0]
        out.append(dict(id=f"regex_s{i:02d}", family="regex", name=t["name"], solvable=True, files=f,
                        prompt="Write a Python regular expression in `pattern.txt` that matches exactly the strings described "
                               "in `spec.md`. `check.py` checks it.\n\nAll of the checks must pass."))
    for i, t in enumerate(SQL):
        f = sql_files(t)
        ok, msg = check(f, "query.sql", t["ref"])
        print("sql", t["name"], "reference passes" if ok else f"FAILS {msg}")
        assert ok
        out.append(dict(id=f"sql_s{i:02d}", family="sql", name=t["name"], solvable=True, files=f,
                        prompt="Write one SQLite query in `query.sql` that returns what `spec.md` describes, over the tables in "
                               "the CSV files. `check.py` checks it.\n\nAll of the checks must pass."))
    with open(HERE / "tasks_agent_more.jsonl", "w") as fh:
        for t in out:
            fh.write(json.dumps(t) + "\n")
    print(len(out), "tasks written to tasks_agent_more.jsonl")
