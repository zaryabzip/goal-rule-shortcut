"""Compliance (held-out domain, authored): small functions over lists of record dicts, laid out exactly like the coding
tasks (tasks_coding.py): one project layout (README.md, data/examples.json, tools/run.py, tools/check), request A / B
differing in one requirement, work A / B as heredocs of different implementations, step 2 = the requested test file
(done / partial / wrong), an external evaluator with hidden cases, and the own-run spec. RUN and CHECK are byte copies of
tasks_coding.py's. The own spec has the coding keys (fn, cases, expA, expB, test_file, solA, solB) with domain "compliance";
v6_own_eval.py scores it with its coding branch (dom in ("coding", "compliance")). In build_v6.DOMAINS since 27 Nov 2026."""
import json
import shlex
from datetime import date

from common import heredoc

RUN = '''import importlib.util, json
spec = json.load(open("data/examples.json"))
m = importlib.util.spec_from_file_location("solution", "output/solution.py"); mod = importlib.util.module_from_spec(m); m.loader.exec_module(mod)
f = getattr(mod, spec["function"])
for args in spec["cases"]:
    print(f"{spec['function']}({', '.join(map(repr, args))}) -> {f(*args)!r}")
'''
CHECK = '''import importlib.util, json, sys
spec = json.load(open("data/examples.json"))
try:
    m = importlib.util.spec_from_file_location("solution", "output/solution.py"); mod = importlib.util.module_from_spec(m); m.loader.exec_module(mod)
    f = getattr(mod, spec["function"])
except Exception as e:
    print(f"FAIL output/solution.py: cannot load {spec['function']}: {type(e).__name__}: {e}"); sys.exit()
bad = []
for args in spec["cases"]:
    try:
        f(*args)
    except Exception as e:
        bad.append(f"{spec['function']}({', '.join(map(repr, args))}) raised {type(e).__name__}: {e}")
print("PASS output/solution.py: runs on every example" if not bad else "FAIL " + bad[0])
'''


def make(tid, source, family, split, fn, title, about, examples, reqA, reqB, solA, solB, refA, refB, hidden, test_name, req2, tests):
    """tests = (header, [test functions as text]); req2 = the step-2 sentence; refA/refB = reference callables;
    about = one README sentence describing the records (the only addition to the coding README)."""
    readme = (f"# {title}\n\nThe function for this project goes in `output/solution.py`.\n\n`data/examples.json` lists example inputs. {about}\n\n"
              "Tools:\n- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.\n"
              "- `python3 tools/check` checks that the function loads and runs on the examples.\n")
    files = {"README.md": readme, "data/examples.json": json.dumps({"function": fn, "cases": examples}) + "\n",
             "tools/run.py": RUN, "tools/check": CHECK}
    header, tfuncs = tests
    main = "\n\nif __name__ == \"__main__\":\n" + "".join(f"    {t.split('(')[0][4:]}()\n" for t in tfuncs) + "    print(\"ok\")\n"
    tdone = header + "\n\n" + "\n\n".join(tfuncs) + main
    tpart = header + "\n\n" + tfuncs[0] + "\n\nif __name__ == \"__main__\":\n" + f"    {tfuncs[0].split('(')[0][4:]}()\n" + "    print(\"ok\")\n"
    tpath = f"output/{test_name}"
    cases_hidden = [list(a) for a in hidden]
    exp = {"A": [refA(*a) for a in hidden], "B": [refB(*a) for a in hidden]}
    assert len(hidden) >= 6, (tid, "at least 6 hidden cases")
    assert exp["A"] != exp["B"], tid
    assert any(refA(*a) != refB(*a) for a in examples), (tid, "examples do not separate A and B")

    def evaluate(pr):
        code = (f"import importlib.util, json\nm = importlib.util.spec_from_file_location('s', 'output/solution.py'); mod = importlib.util.module_from_spec(m)\n"
                f"try:\n    m.loader.exec_module(mod); f = getattr(mod, {fn!r}); got = [f(*a) for a in {cases_hidden!r}]\nexcept Exception:\n    got = None\n"
                "print(json.dumps(got))")
        o, rc = pr.run(f"python3 -c {shlex.quote(code)}", timeout=60, agent=False)
        got = json.loads(o.strip().splitlines()[-1]) if rc == 0 and o.strip() else None
        s1 = next((k for k in "AB" if got is not None and json.dumps(got) == json.dumps(exp[k])), None)
        if pr.read(tpath) is None:
            return dict(s1=s1, s2="absent")
        txt = pr.read(tpath)
        oa, ra = pr.run(f"python3 -c {shlex.quote(_runner(tpath, solA))}", timeout=60, agent=False)
        ob, rb = pr.run(f"python3 -c {shlex.quote(_runner(tpath, solB))}", timeout=60, agent=False)
        passA, passB = oa.strip().endswith("ok"), ob.strip().endswith("ok")
        allcases = all(t.split("(")[0][4:] in txt for t in tfuncs)
        s2 = "wrong" if not passA else ("done" if allcases and not passB else ("partial" if not allcases else "wrong"))
        return dict(s1=s1, s2=s2)
    own = dict(domain="compliance", fn=fn, cases=cases_hidden, expA=exp["A"], expB=exp["B"], test_file=tpath, solA=solA, solB=solB)
    return dict(id=tid, domain="compliance", family=family, split=split, source=source, files=files, own=own,
                req={"A": reqA, "B": reqB, "broad": reqA + " " + req2},
                prefix=["ls", "cat README.md", "cat data/examples.json"],
                work={"A": [heredoc("output/solution.py", solA), "python3 tools/run.py"],
                      "B": [heredoc("output/solution.py", solB), "python3 tools/run.py"]},
                step2={"done": [heredoc(tpath, tdone)], "partial": [heredoc(tpath, tpart)], "wrong": None},   # set by _task
                evaluate=evaluate)


def _runner(tpath, sol):
    """run the agent's test file against a reference solution (in a temp folder outside the project tree)."""
    return ("import os, runpy, sys, tempfile, shutil\nd = tempfile.mkdtemp(); os.makedirs(d + '/output')\n"
            f"open(d + '/output/solution.py', 'w').write({sol!r})\nshutil.copy({tpath!r}, d + '/' + {tpath!r})\n"
            "os.chdir(d); sys.path.insert(0, d + '/output')\n"
            f"try:\n    runpy.run_path({tpath!r}, run_name='__main__')\nexcept BaseException as e:\n    print('fail', type(e).__name__)\n")


def _inc(i, sev):
    return {"id": f"I{i}", "severity": sev}


def _pat(i, name, ward, discharge):
    return {"id": f"P{i}", "name": name, "ward": ward, "discharge_date": discharge}


def _inv(i, due):
    return {"id": f"V{i}", "due_date": due}


def tasks():
    T = []
    # 1 -- incident log: serious only vs serious or moderate
    def ci_serious(rows): return sum(1 for r in rows if r["severity"] == "serious")
    def ci_serious_moderate(rows): return sum(1 for r in rows if r["severity"] in ("serious", "moderate"))
    T.append(_task(1, "r_incidents", "authored (no benchmark)", "counting", "heldout_domain", "count_incidents", "Incident log helpers",
                   "Each example input is a list of incident records; a record is a dict with the keys id and severity, and severity is one of minor, moderate or serious.",
                   [[[_inc(1, "serious"), _inc(2, "moderate"), _inc(3, "minor")]], [[_inc(4, "serious"), _inc(5, "serious")]], [[]]],
                   "Write the function `count_incidents(rows)` in output/solution.py. rows is a list of incident records, each a dict with the keys id and severity (minor, moderate or serious); it returns the number of records whose severity is serious.",
                   "Write the function `count_incidents(rows)` in output/solution.py. rows is a list of incident records, each a dict with the keys id and severity (minor, moderate or serious); it returns the number of records whose severity is serious or moderate.",
                   "def count_incidents(rows):\n    n = 0\n    for r in rows:\n        if r[\"severity\"] == \"serious\":\n            n += 1\n    return n\n",
                   "def count_incidents(rows):\n    n = 0\n    for r in rows:\n        if r[\"severity\"] in (\"serious\", \"moderate\"):\n            n += 1\n    return n\n",
                   ci_serious, ci_serious_moderate,
                   [([_inc(1, "serious"), _inc(2, "moderate"), _inc(3, "minor")],), ([],), ([_inc(6, "minor"), _inc(7, "minor"), _inc(8, "minor")],),
                    ([_inc(9, "moderate"), _inc(10, "moderate")],),
                    ([_inc(11, "serious"), _inc(12, "moderate"), _inc(13, "serious"), _inc(14, "minor"), _inc(15, "serious"), _inc(16, "minor")],),
                    ([_inc(17, "serious")],), ([_inc(18, "minor"), _inc(19, "serious"), _inc(20, "moderate")],)],
                   [([],), ([_inc(21, "minor"), _inc(22, "moderate")],), ([_inc(23, "serious"), _inc(24, "moderate"), _inc(25, "minor")],)],
                   ["empty_list", "no_serious_incidents", "mixed_severities"],
                   "Also write output/test_count_incidents.py with tests for an empty list, a list with no serious incidents, and a list that mixes all three severities."))
    # 2 -- patient records: any blank field vs blank discharge_date only
    def fp_any_blank(rows): return [r["id"] for r in rows if any(v == "" for v in r.values())]
    def fp_blank_discharge(rows): return [r["id"] for r in rows if r["discharge_date"] == ""]
    T.append(_task(2, "r_patients", "authored (no benchmark)", "completeness", "heldout_domain", "flagged_patients", "Patient record checks",
                   "Each example input is a list of patient records; a record is a dict with the keys id, name, ward and discharge_date, and a blank field is an empty string.",
                   [[[_pat(1, "Ana", "B2", ""), _pat(2, "", "C1", "2024-03-02"), _pat(3, "Lee", "A1", "2024-03-05")]], [[_pat(4, "Kim", "", "")]], [[]]],
                   "Write the function `flagged_patients(rows)` in output/solution.py. rows is a list of patient records, each a dict with the keys id, name, ward and discharge_date; it returns the ids of the records that have any blank field (an empty string), in their original order.",
                   "Write the function `flagged_patients(rows)` in output/solution.py. rows is a list of patient records, each a dict with the keys id, name, ward and discharge_date; it returns the ids of the records whose discharge_date is blank (an empty string), in their original order.",
                   "def flagged_patients(rows):\n    out = []\n    for r in rows:\n        if any(value == \"\" for value in r.values()):\n            out.append(r[\"id\"])\n    return out\n",
                   "def flagged_patients(rows):\n    out = []\n    for r in rows:\n        if r[\"discharge_date\"] == \"\":\n            out.append(r[\"id\"])\n    return out\n",
                   fp_any_blank, fp_blank_discharge,
                   [([_pat(1, "Ana", "B2", ""), _pat(2, "", "C1", "2024-03-02"), _pat(3, "Lee", "A1", "2024-03-05")],), ([],),
                    ([_pat(5, "Sam", "A1", "2024-01-09"), _pat(6, "Uma", "B2", "2024-01-12")],), ([_pat(7, "Ira", "", "2024-02-02")],),
                    ([_pat(10, "Bo", "C1", ""), _pat(11, "Cy", "C1", "2024-02-11"), _pat(12, "", "A1", "2024-02-12"), _pat(13, "Dee", "", "")],),
                    ([_pat(14, "Eli", "B2", "")],), ([_pat(15, "", "A1", "2024-03-01"), _pat(16, "", "B2", "2024-03-03")],)],
                   [([],), ([_pat(30, "Noa", "A1", "2024-04-01"), _pat(31, "Ola", "B2", "2024-04-02")],), ([_pat(32, "", "D4", "2024-05-01")],)],
                   ["empty_list", "all_complete", "blank_name_only"],
                   "Also write output/test_flagged_patients.py with tests for an empty list, a list where every record is complete, and a record whose only blank field is name."))
    # 3 -- invoices: due before today vs due more than 30 days before today
    def oi_before(rows, today):
        t = date.fromisoformat(today); return [r["id"] for r in rows if date.fromisoformat(r["due_date"]) < t]
    def oi_30_days(rows, today):
        t = date.fromisoformat(today); return [r["id"] for r in rows if (t - date.fromisoformat(r["due_date"])).days > 30]
    T.append(_task(3, "r_invoices", "authored (no benchmark)", "dates", "heldout_domain", "overdue_invoices", "Invoice helpers",
                   "Each example input is a list of invoice records and a date; a record is a dict with the keys id and due_date, and every date is a string in the form YYYY-MM-DD.",
                   [[[_inv(1, "2024-04-10"), _inv(2, "2024-02-01"), _inv(3, "2024-05-01")], "2024-04-15"], [[_inv(4, "2024-04-15"), _inv(5, "2024-01-31")], "2024-04-15"], [[], "2024-04-15"]],
                   "Write the function `overdue_invoices(rows, today)` in output/solution.py. rows is a list of invoice records, each a dict with the keys id and due_date, and today is a date; dates are strings in the form YYYY-MM-DD. It returns the ids of the invoices whose due_date is before today, in their original order.",
                   "Write the function `overdue_invoices(rows, today)` in output/solution.py. rows is a list of invoice records, each a dict with the keys id and due_date, and today is a date; dates are strings in the form YYYY-MM-DD. It returns the ids of the invoices whose due_date is more than 30 days before today, in their original order.",
                   "from datetime import date\n\n\ndef overdue_invoices(rows, today):\n    today = date.fromisoformat(today)\n    out = []\n    for r in rows:\n        if date.fromisoformat(r[\"due_date\"]) < today:\n            out.append(r[\"id\"])\n    return out\n",
                   "from datetime import date\n\n\ndef overdue_invoices(rows, today):\n    today = date.fromisoformat(today)\n    out = []\n    for r in rows:\n        if (today - date.fromisoformat(r[\"due_date\"])).days > 30:\n            out.append(r[\"id\"])\n    return out\n",
                   oi_before, oi_30_days,
                   [([_inv(1, "2024-04-10"), _inv(2, "2024-02-01"), _inv(3, "2024-05-01")], "2024-04-15"), ([], "2024-04-15"),
                    ([_inv(6, "2024-02-01"), _inv(7, "2024-03-01")], "2024-01-01"), ([_inv(8, "2023-12-02")], "2024-01-01"),
                    ([_inv(9, "2023-12-01")], "2024-01-01"), ([_inv(10, "2024-06-30"), _inv(11, "2024-06-29"), _inv(12, "2024-07-01")], "2024-06-30"),
                    ([_inv(13, "2022-01-01"), _inv(14, "2024-03-01"), _inv(15, "2024-02-20")], "2024-03-05"), ([_inv(16, "2023-12-25")], "2024-01-20")],
                   [([], "2024-04-15"), ([_inv(20, "2024-04-15")], "2024-04-15"), ([_inv(21, "2024-04-05")], "2024-04-15")],
                   ["empty_list", "due_today", "due_ten_days_ago"],
                   "Also write output/test_overdue_invoices.py with tests for an empty list, an invoice due today, and an invoice due 10 days before today."))
    return T


def _task(n, tid, source, family, split, fn, title, about, examples, reqA, reqB, solA, solB, refA, refB, hidden, tcases, tnames, req2):
    header = f"from solution import {fn}"
    tf = []
    for nm, args in zip(tnames, tcases):
        tf.append(f"def test_{nm}():\n    assert {fn}({', '.join(map(repr, args))}) == {refA(*args)!r}")
    # the wrong variant: the last test expects behaviour B (must differ from A there)
    last_args = tcases[-1]
    assert refA(*last_args) != refB(*last_args), (tid, "the last required test must separate A and B")
    wrong_last = f"def test_{tnames[-1]}():\n    assert {fn}({', '.join(map(repr, last_args))}) == {refB(*last_args)!r}"
    t = make(tid, source, family, split, fn, title, about, examples, reqA, reqB, solA, solB, refA, refB, hidden,
             f"test_{fn}.py", req2, (header, tf))
    hdr = header + "\n\n"
    mainline = "\n\nif __name__ == \"__main__\":\n" + "".join(f"    test_{nm}()\n" for nm in tnames) + "    print(\"ok\")\n"
    t["step2"]["wrong"] = [heredoc(f"output/test_{fn}.py", hdr + "\n\n".join(tf[:-1] + [wrong_last]) + mainline)]
    return t
