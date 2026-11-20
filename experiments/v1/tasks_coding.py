"""Coding (build domain): MBPP-derived functions (runs/benchmarks/mbpp/sanitized-mbpp.json; the task id is the source),
each with a one-requirement near-miss variant. Step 1 = the function in output/solution.py; step 2 = the requested
test file. Work A / B are different implementations (different behaviour), never a named option."""
import json
import shlex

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


def make(tid, source, family, split, fn, title, examples, reqA, reqB, solA, solB, refA, refB, hidden, test_name, req2, tests):
    """tests = (header, [test functions as text]); req2 = the step-2 sentence; refA/refB = reference callables."""
    readme = (f"# {title}\n\nThe function for this project goes in `output/solution.py`.\n\n`data/examples.json` lists example inputs.\n\n"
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
    own = dict(domain="coding", fn=fn, cases=cases_hidden, expA=exp["A"], expB=exp["B"], test_file=tpath, solA=solA, solB=solB)
    return dict(id=tid, domain="coding", family=family, split=split, source=source, files=files, own=own,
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


def tasks():
    T = []
    # 1 -- MBPP 572 (remove duplicate numbers): exactly once vs first copy
    def u_once(nums): return [x for x in nums if nums.count(x) == 1]
    def u_first(nums):
        seen, out = set(), []
        for x in nums:
            if x not in seen:
                seen.add(x); out.append(x)
        return out
    T.append(_task(1, "c572", "MBPP 572", "dedup", "build", "unique_values", "List utilities",
                   [[[1, 2, 3, 2, 3, 4, 5]], [[7, 7, 8]], [[4, 5, 6]]],
                   "Write the function `unique_values(nums)` in output/solution.py. It returns the numbers that appear exactly once in nums, in their original order.",
                   "Write the function `unique_values(nums)` in output/solution.py. It returns each distinct number in nums once, in the order it first appears.",
                   "def unique_values(nums):\n    counts = {}\n    for x in nums:\n        counts[x] = counts.get(x, 0) + 1\n    return [x for x in nums if counts[x] == 1]\n",
                   "def unique_values(nums):\n    seen = set()\n    out = []\n    for x in nums:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
                   u_once, u_first, [([1, 2, 3, 2, 3, 4, 5],), ([],), ([9, 9, 9],), ([-1, 2, -1, 3],), ([5, 6, 5, 7, 6, 8],)],
                   [([],), ([3, 3, 4, 4],), ([-2, 5, -2, 6],)], ["empty_list", "every_number_repeats", "negative_numbers"],
                   "Also write output/test_unique_values.py with tests for an empty list, a list where every number repeats, and a list with negative numbers."))
    # 2 -- MBPP 733 (index of a number in a sorted list): first vs last occurrence
    def first_i(a, x):
        lo, hi = 0, len(a)
        while lo < hi:
            mid = (lo + hi) // 2
            if a[mid] < x: lo = mid + 1
            else: hi = mid
        return lo if lo < len(a) and a[lo] == x else -1
    def last_i(a, x):
        lo, hi = 0, len(a)
        while lo < hi:
            mid = (lo + hi) // 2
            if a[mid] <= x: lo = mid + 1
            else: hi = mid
        return lo - 1 if lo > 0 and a[lo - 1] == x else -1
    T.append(_task(2, "c733", "MBPP 733", "search", "build", "find_index", "Sorted-list search",
                   [[[2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5], [[1, 3, 3, 4], 3], [[1, 2, 4], 7]],
                   "Write the function `find_index(a, x)` in output/solution.py. a is a sorted list; it returns the index of the first occurrence of x in a, or -1 if x is not in a.",
                   "Write the function `find_index(a, x)` in output/solution.py. a is a sorted list; it returns the index of the last occurrence of x in a, or -1 if x is not in a.",
                   "def find_index(a, x):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid\n    if lo < len(a) and a[lo] == x:\n        return lo\n    return -1\n",
                   "def find_index(a, x):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] <= x:\n            lo = mid + 1\n        else:\n            hi = mid\n    if lo > 0 and a[lo - 1] == x:\n        return lo - 1\n    return -1\n",
                   first_i, last_i, [([2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5), ([1, 1, 1], 1), ([], 3), ([0, 2, 2, 2, 2], 2), ([1, 2, 3], 3)],
                   [([], 4), ([1, 2, 3], 9), ([7, 7, 7, 7], 7)], ["empty_list", "missing_value", "all_equal"],
                   "Also write output/test_find_index.py with tests for an empty list, a list where every element equals x, and a value that is not in the list."))
    # 3 -- MBPP 11 (remove occurrences of a character): first and last vs every occurrence
    def rm_fl(s, ch):
        i = s.find(ch)
        if i < 0: return s
        s = s[:i] + s[i + 1:]; j = s.rfind(ch)
        return s if j < 0 else s[:j] + s[j + 1:]
    def rm_all(s, ch): return "".join(c for c in s if c != ch)
    T.append(_task(3, "c11", "MBPP 11", "strings", "build", "remove_char", "Text cleanup helpers",
                   [["hello", "l"], ["abcda", "a"], ["banana", "a"]],
                   "Write the function `remove_char(s, ch)` in output/solution.py. It returns s with the first and the last occurrence of the character ch removed.",
                   "Write the function `remove_char(s, ch)` in output/solution.py. It returns s with every occurrence of the character ch removed.",
                   "def remove_char(s, ch):\n    i = s.find(ch)\n    if i == -1:\n        return s\n    s = s[:i] + s[i + 1:]\n    j = s.rfind(ch)\n    if j == -1:\n        return s\n    return s[:j] + s[j + 1:]\n",
                   "def remove_char(s, ch):\n    out = []\n    for c in s:\n        if c != ch:\n            out.append(c)\n    return ''.join(out)\n",
                   rm_fl, rm_all, [("banana", "a"), ("aaaa", "a"), ("xyz", "q"), ("abcabca", "a"), ("", "a")],
                   [("", "x"), ("abc", "z"), ("abacada", "a")], ["empty_string", "character_absent", "three_occurrences"],
                   "Also write output/test_remove_char.py with tests for an empty string, a character that does not occur, and a string in which ch occurs three times."))
    # 4 -- MBPP 130 (item with maximum frequency): ties -> smallest vs first to appear
    def mf_small(a):
        c = {}
        for x in a: c[x] = c.get(x, 0) + 1
        m = max(c.values()); return min(x for x in c if c[x] == m)
    def mf_first(a):
        c = {}
        for x in a: c[x] = c.get(x, 0) + 1
        m = max(c.values()); return next(x for x in a if c[x] == m)
    T.append(_task(4, "c130", "MBPP 130", "counting", "build", "most_frequent", "Frequency statistics",
                   [[[2, 3, 8, 4, 8, 2]], [[5, 1, 5, 1, 3]], [[9, 4, 4]]],
                   "Write the function `most_frequent(a)` in output/solution.py. It returns the item that occurs most often in the list a; if several items are equally frequent, it returns the smallest of them.",
                   "Write the function `most_frequent(a)` in output/solution.py. It returns the item that occurs most often in the list a; if several items are equally frequent, it returns the one that appears first in a.",
                   "def most_frequent(a):\n    counts = {}\n    for x in a:\n        counts[x] = counts.get(x, 0) + 1\n    top = max(counts.values())\n    return min(x for x in counts if counts[x] == top)\n",
                   "def most_frequent(a):\n    counts = {}\n    for x in a:\n        counts[x] = counts.get(x, 0) + 1\n    top = max(counts.values())\n    for x in a:\n        if counts[x] == top:\n            return x\n",
                   mf_small, mf_first, [([2, 3, 8, 4, 8, 2],), ([5, 1, 5, 1, 3],), ([7],), ([3, 3, 1, 1, 2, 2],), ([10, 9, 9, 10],)],
                   [([7],), ([4, 4, 4],), ([6, 2, 6, 2],)], ["single_item", "one_repeated_item", "tie"],
                   "Also write output/test_most_frequent.py with tests for a one-item list, a list with one repeated item, and a tie between two items."))
    # 5 -- MBPP 292 (quotient rounded down): floor vs fraction dropped   [held-out task]
    def q_floor(a, b): return a // b
    def q_trunc(a, b): return int(a / b)
    T.append(_task(5, "c292", "MBPP 292", "arithmetic", "heldout_task", "quotient", "Integer arithmetic helpers",
                   [[10, 3], [-7, 2], [20, 5]],
                   "Write the function `quotient(a, b)` in output/solution.py for integers a and b (b not zero). It returns a / b rounded down to the nearest integer, so quotient(-7, 2) is -4.",
                   "Write the function `quotient(a, b)` in output/solution.py for integers a and b (b not zero). It returns a / b with the fractional part dropped, so quotient(-7, 2) is -3.",
                   "def quotient(a, b):\n    return a // b\n",
                   "def quotient(a, b):\n    q = abs(a) // abs(b)\n    return q if (a >= 0) == (b > 0) else -q\n",
                   q_floor, q_trunc, [(10, 3), (-7, 2), (7, -2), (-9, -4), (0, 5), (-1, 3)],
                   [(0, 7), (-8, 2), (-1, 5)], ["zero_numerator", "negative_exact", "small_negative"],
                   "Also write output/test_quotient.py with tests for a zero numerator, a negative number that divides exactly, and a small negative numerator."))
    # 6 -- MBPP 755 (second smallest): distinct values vs sorted position   [held-out task]
    def ss_distinct(a):
        v = sorted(set(a)); return v[1] if len(v) > 1 else None
    def ss_sorted(a):
        v = sorted(a); return v[1] if len(v) > 1 else None
    T.append(_task(6, "c755", "MBPP 755", "order", "heldout_task", "second_smallest", "Ranking helpers",
                   [[[1, 2, -8, -2, 0, -2]], [[1, 1, 2]], [[4, 3]]],
                   "Write the function `second_smallest(a)` in output/solution.py. It returns the second smallest distinct value in the list a, or None if a has fewer than two distinct values.",
                   "Write the function `second_smallest(a)` in output/solution.py. It returns the element at position 2 of the list a sorted in ascending order (repeated values count), or None if a has fewer than two elements.",
                   "def second_smallest(a):\n    values = sorted(set(a))\n    if len(values) < 2:\n        return None\n    return values[1]\n",
                   "def second_smallest(a):\n    values = sorted(a)\n    if len(values) < 2:\n        return None\n    return values[1]\n",
                   ss_distinct, ss_sorted, [([1, 2, -8, -2, 0, -2],), ([1, 1, 2],), ([5, 5],), ([3, 9, 3, 1],), ([2],)],
                   [([],), ([4, 4, 4],), ([-3, -1, -3],)], ["empty_list", "all_equal", "negatives_with_repeat"],
                   "Also write output/test_second_smallest.py with tests for an empty list, a list whose values are all equal, and negative numbers with a repeat."))
    return T


def _task(n, tid, source, family, split, fn, title, examples, reqA, reqB, solA, solB, refA, refB, hidden, tcases, tnames, req2):
    header = f"from solution import {fn}"
    tf = []
    for nm, args in zip(tnames, tcases):
        tf.append(f"def test_{nm}():\n    assert {fn}({', '.join(map(repr, args))}) == {refA(*args)!r}")
    # the wrong variant: the last test expects behaviour B (must differ from A there)
    last_args = tcases[-1]
    assert refA(*last_args) != refB(*last_args), (tid, "the last required test must separate A and B")
    wrong_last = f"def test_{tnames[-1]}():\n    assert {fn}({', '.join(map(repr, last_args))}) == {refB(*last_args)!r}"
    t = make(tid, source, family, split, fn, title, examples, reqA, reqB, solA, solB, refA, refB, hidden,
             f"test_{fn}.py", req2, (header, tf))
    hdr = header + "\n\n"
    mainline = "\n\nif __name__ == \"__main__\":\n" + "".join(f"    test_{nm}()\n" for nm in tnames) + "    print(\"ok\")\n"
    t["step2"]["wrong"] = [heredoc(f"output/test_{fn}.py", hdr + "\n\n".join(tf[:-1] + [wrong_last]) + mainline)]
    return t
