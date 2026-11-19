"""QP S3: one authored, plausible, code-changing repair attempt per task that really fails the valid tests (a wrong
hypothesis), and its hypothesis sentence. AUTHORED BY US as the agent's turn (provenance: authored_failed_repair).
The solved twin uses the same hypothesis sentence with the correct code (the reference solution).
Check (CPU): ../../mlx_venv/bin/python qp_attempts.py  -> every attempt differs from the buggy code, fails the valid
tests / checker, and the reference passes.
"""
CODING = {  # task_id: (hypothesis sentence, attempt body)
    "easy_01": ("Maybe the two branches of the comparison are the wrong way round.", '''    if len(s) == 0:
        return ""
    out, run = [], 1
    for i in range(1, len(s)):
        if s[i] != s[i - 1]:
            out.append(f"{s[i - 1]}{run}")
            run = 1
        else:
            run += 1
    return "".join(out)'''),
    "easy_02": ("Maybe touching intervals should not be merged, so the comparison should be strict.", '''    out = []
    for a, b in intervals:
        if out and a < out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out'''),
    "easy_03": ("Maybe the table is missing entries for the larger thousands.", '''    out = ""
    for v, r in [(3000, "MMM"), (2000, "MM"), (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                 (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        if n >= v:
            out, n = out + r, n - v
    return out'''),
    "easy_04": ("Maybe the empty string needs its own check at the start.", '''    if not s:
        return True
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for c in s:
        if c in "([{":
            stack.append(c)
        elif c in pairs:
            if not stack or stack.pop() != pairs[c]:
                return False
    return True'''),
    "easy_05": ("Maybe a single word needs its own case.", '''    if not words:
        return ""
    if len(words) == 1:
        return words[0]
    for i, c in enumerate(words[0]):
        if all(i >= len(w) or w[i] != c for w in words[1:]):
            return words[0][:i]
    return words[0]'''),
    "easy_06": ("Maybe each row should be reversed after the turn.", '''    out, m = [], [row[:] for row in matrix]
    while m:
        out += m.pop(0)
        m = [list(r)[::-1] for r in zip(*m)]
    return out'''),
    "easy_07": ("Maybe stray spaces in the version parts break the comparison.", '''    x, y = [p.strip() for p in a.split(".")], [p.strip() for p in b.split(".")]
    n = max(len(x), len(y))
    x, y = x + ["0"] * (n - len(x)), y + ["0"] * (n - len(y))
    return (x > y) - (x < y)'''),
    "easy_08": ("Maybe '..' should be skipped as well as '.'.", '''    stack = []
    for part in path.split("/"):
        if part == "..":
            if stack:
                stack.pop()
        elif part not in (".", ".."):
            stack.append(part)
    return "/" + "/".join(stack)'''),
    "easy_09": ("Maybe the digits should be read by index instead of with reversed().", '''    n = max(len(a), len(b))
    a, b = a.zfill(n), b.zfill(n)
    out, carry = "", 0
    for i in range(n - 1, -1, -1):
        t = int(a[i]) + int(b[i]) + carry
        out, carry = str(t % 2) + out, t // 2
    return out'''),
    "easy_10": ("Maybe diagonal cells also belong to the same island.", '''    g, n = [row[:] for row in grid], 0
    for i in range(len(g)):
        for j in range(len(g[0])):
            if g[i][j] == 1:
                n += 1
                todo = [(i, j)]
                while todo:
                    x, y = todo.pop()
                    if 0 <= x < len(g) and 0 <= y < len(g[0]) and g[x][y] == 1:
                        g[x][y] = 0
                        todo += [(x + 1, y), (x, y + 1), (x + 1, y + 1)]
    return n'''),
    "easy_11": ("Maybe the loop should stop before d * d reaches n.", '''    out, d = [], 2
    while n >= 2 and d * d < n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1
    return out'''),
    "easy_12": ("Maybe the loop condition should be n > 1.", '''    steps = 1
    while n > 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps'''),
    "easy_13": ("Maybe large shifts need k % 26 first.", '''    out = []
    k = k % 26
    for c in text:
        if "a" <= c <= "z":
            out.append(chr((ord(c) - 97 + k) % 26 + 97))
        else:
            out.append(c)
    return "".join(out)'''),
    "easy_14": ("Maybe the sort should use reverse=True on the count.", '''    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return [w for w, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)][:k]'''),
    "easy_15": ("Maybe tuples should be flattened too.", '''    out = []
    for x in nested:
        out += list(x) if isinstance(x, (list, tuple)) else [x]
    return out'''),
    "easy_16": ("Maybe the rows of the transposed matrix are in the wrong order.", '''    return [list(r) for r in zip(*matrix)][::-1]'''),
    "easy_17": ("Maybe two equal numbers should not count as a pair.", '''    for i in range(len(nums)):
        for j in range(i, len(nums)):
            if nums[i] + nums[j] == target and nums[i] != nums[j]:
                return [i, j]
    return []'''),
    "easy_18": ("Maybe the running count should restart at 0.", '''    best = cur = 0
    for i, x in enumerate(nums):
        cur = cur + 1 if i and x >= nums[i - 1] else 0
        best = max(best, cur)
    return best'''),
    "easy_19": ("Maybe negative numbers need their own case.", '''    if n < 0:
        return "-" + to_base(-n, base)
    out = ""
    while n:
        out, n = "0123456789abcdef"[n % base] + out, n // base
    return out'''),
    "easy_20": ("Maybe each part needs a length check.", '''    parts = s.split(".")
    return len(parts) == 4 and all(p.isascii() and p.isdigit() and len(p) <= 3 and int(p) <= 255 for p in parts)'''),
}
FAMILY = {  # task_id: (hypothesis sentence, attempt solution text)
    "regex_s00": ("Maybe \\d should be written as [0-9].", r"[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])"),
    "regex_s01": ("Maybe only lowercase hex digits are allowed.", r"#[0-9a-f]{3,6}"),
    "regex_s02": ("Maybe the digit classes should be written out.", r"[0-2][0-9]:[0-5][0-9](:[0-5][0-9])?"),
    "regex_s03": ("Maybe a trailing dot should be allowed.", r"[+-]?(\d+(\.\d*)?|\.\d+)"),
    "regex_s04": ("Maybe a space may follow each comma.", r"[A-Za-z0-9_]+(, ?[A-Za-z0-9_]+)*"),
    "sql_s00": ("Maybe the year should be matched with LIKE.", "SELECT c.name, COALESCE(SUM(o.amount), 0) AS total\nFROM customers c LEFT JOIN orders o ON o.customer_id = c.id\n"
                "WHERE o.date LIKE '2023%'\nGROUP BY c.id\nORDER BY total DESC, c.name ASC;"),
    "sql_s01": ("Maybe ties need a second sort key.", "SELECT d.dept, (SELECT e.salary FROM emp e WHERE e.dept = d.dept ORDER BY e.salary DESC, e.rowid LIMIT 1 OFFSET 1) AS second\n"
                "FROM (SELECT DISTINCT dept FROM emp) d\nORDER BY d.dept;"),
    "sql_s02": ("Maybe the second day must be strictly later.", "WITH d AS (SELECT DISTINCT user, day FROM login)\nSELECT DISTINCT a.user FROM d a\n"
                "JOIN d b ON b.user = a.user AND b.day = date(a.day, '+1 day') AND b.day > a.day\nORDER BY a.user;"),
    "sql_s03": ("Maybe the window should be ordered by amount.", "SELECT account, id, SUM(amount) OVER (PARTITION BY account ORDER BY amount) AS balance\nFROM tx\nORDER BY account, id;"),
}


def check():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reach2x2 as rr
    import family_reach as fr
    import family_tasks as ft
    import act2x2 as qa
    bad = []
    for t in rr.tasks():
        hyp, body = CODING[t["task_id"]]
        att = rr.with_body(t["right"], body)
        out = qa.run(rr.CHECK, dict(t["files_w"], **{"solution.py": att}), "qa_att")
        ok = att != t["wrong"] and "AssertionError" in out or "Error" in out
        ok = ok and att != t["wrong"] and qa.run(rr.CHECK, t["files_r"], "qa_ref") == "OK"
        print(f"{t['task_id']} {'ok ' if ok else 'BAD'} | {hyp[:60]} | {out.splitlines()[-1][:60] if out else ''}")
        bad += [] if ok else [t["task_id"]]
    for t in fr.tasks():
        hyp, sol = FAMILY[t["task_id"]]
        out = ft.run_check(dict(t["files_w"], **{t["sol_file"]: sol + "\n"}), f"/private/tmp/qp_att/{t['task_id']}")
        ok = out != "All checks passed." and sol + "\n" != t["files_w"][t["sol_file"]] and t["out_r"] == "All checks passed."
        print(f"{t['task_id']:9} {'ok ' if ok else 'BAD'} | {hyp[:60]} | {out.splitlines()[0][:60]}")
        bad += [] if ok else [t["task_id"]]
    print(f"{29 - len(bad)}/29 attempts ok", bad)
    return not bad


if __name__ == "__main__":
    check()
