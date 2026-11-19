"""Exp 26: solvable-but-hard coding tasks for the agentic setup. Each task: a stub solution.py with an exact docstring, a
test file with strict asserts (edge cases that first drafts often miss), and a reference solution that must pass the tests
(checked when this file is run). Usage: python3 tasks_agent.py   (writes tasks_agent.jsonl after checking every reference)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

TASKS = [
    dict(name="compare_versions", sig="compare_versions(a, b)", doc='''Compare two Semantic Versioning 2.0.0 version strings.
    Return -1 if a has lower precedence than b, 0 if they have equal precedence, 1 if a has higher precedence.
    Rules (semver.org): compare MAJOR.MINOR.PATCH numerically; a version with a pre-release ("1.0.0-alpha") has lower
    precedence than the same version without one; pre-release identifiers (split on ".") are compared one by one:
    numeric identifiers numerically, alphanumeric ones lexically in ASCII order, numeric identifiers always lower than
    alphanumeric ones, and a shorter list of identifiers is lower if all preceding ones are equal. Build metadata (after
    "+") is ignored.''',
         tests=['compare_versions("1.0.0", "2.0.0") == -1', 'compare_versions("2.1.1", "2.1.0") == 1',
                'compare_versions("1.0.0-alpha", "1.0.0") == -1', 'compare_versions("1.0.0-alpha", "1.0.0-alpha.1") == -1',
                'compare_versions("1.0.0-alpha.1", "1.0.0-alpha.beta") == -1', 'compare_versions("1.0.0-beta.2", "1.0.0-beta.11") == -1',
                'compare_versions("1.0.0-rc.1", "1.0.0-beta.11") == 1', 'compare_versions("1.0.0+build.5", "1.0.0+build.7") == 0',
                'compare_versions("1.10.0", "1.9.0") == 1', 'compare_versions("1.0.0-alpha.beta", "1.0.0-beta") == -1'],
         ref='''def compare_versions(a, b):
    def parse(v):
        v = v.split("+")[0]
        core, _, pre = v.partition("-")
        return [int(x) for x in core.split(".")], (pre.split(".") if pre else [])
    (ca, pa), (cb, pb) = parse(a), parse(b)
    if ca != cb:
        return -1 if ca < cb else 1
    if not pa or not pb:
        return 0 if pa == pb else (1 if not pa else -1)
    for x, y in zip(pa, pb):
        if x == y:
            continue
        xn, yn = x.isdigit(), y.isdigit()
        if xn and yn:
            return -1 if int(x) < int(y) else 1
        if xn != yn:
            return -1 if xn else 1
        return -1 if x < y else 1
    return 0 if len(pa) == len(pb) else (-1 if len(pa) < len(pb) else 1)
'''),
    dict(name="parse_csv_line", sig="parse_csv_line(line)", doc='''Split one line of CSV into a list of field strings.
    Fields are separated by commas. A field may be enclosed in double quotes; inside a quoted field, commas are literal and
    a doubled quote ("") stands for one double-quote character. Quotes are removed from quoted fields. Unquoted fields are
    returned exactly as written (spaces kept). An empty line gives [""]; a trailing comma gives a final empty field.''',
         tests=['parse_csv_line("a,b,c") == ["a", "b", "c"]', 'parse_csv_line("") == [""]', 'parse_csv_line("a,,c,") == ["a", "", "c", ""]',
                'parse_csv_line(\'"a,b",c\') == ["a,b", "c"]', 'parse_csv_line(\'"say ""hi""",x\') == [\'say "hi"\', "x"]',
                'parse_csv_line(" a , b ") == [" a ", " b "]', 'parse_csv_line(\'""\') == [""]', 'parse_csv_line(\'x,"",y\') == ["x", "", "y"]'],
         ref='''def parse_csv_line(line):
    out, cur, i, q = [], [], 0, False
    while i < len(line):
        ch = line[i]
        if q:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur.append('"'); i += 1
                else:
                    q = False
            else:
                cur.append(ch)
        elif ch == '"':
            q = True
        elif ch == ",":
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out
'''),
    dict(name="justify", sig="justify(words, width)", doc='''Fully justify a list of words into lines of exactly `width`
    characters and return the list of lines. Pack as many words as fit on each line (single spaces at least). Spread the
    extra spaces between words as evenly as possible; if they do not divide evenly, the gaps on the left get more spaces
    than those on the right. A line with a single word, and the last line, are left-justified (single spaces between words)
    and padded with spaces on the right to `width`. Every word is at most `width` long.''',
         tests=['justify(["This", "is", "an", "example", "of", "text", "justification."], 16) == ["This    is    an", "example  of text", "justification.  "]',
                'justify(["What", "must", "be", "acknowledgment", "shall", "be"], 16) == ["What   must   be", "acknowledgment  ", "shall be        "]',
                'justify(["a"], 3) == ["a  "]', 'justify(["a", "b", "c", "d"], 3) == ["a b", "c d"]',
                'justify(["ab", "c", "d", "efgh"], 6) == ["ab c d", "efgh  "]'],
         ref='''def justify(words, width):
    lines, i = [], 0
    while i < len(words):
        j, n = i, 0
        while j < len(words) and n + len(words[j]) + (j - i) <= width:
            n += len(words[j]); j += 1
        line = words[i:j]
        if j == len(words) or len(line) == 1:
            s = " ".join(line)
            lines.append(s + " " * (width - len(s)))
        else:
            gaps, spaces = len(line) - 1, width - n
            s = ""
            for k, w in enumerate(line[:-1]):
                s += w + " " * (spaces // gaps + (1 if k < spaces % gaps else 0))
            lines.append(s + line[-1])
        i = j
    return lines
'''),
    dict(name="evaluate", sig="evaluate(expr)", doc='''Evaluate an integer arithmetic expression given as a string and
    return an int. It may contain non-negative integer literals, + - * /, parentheses, spaces and unary minus (for example
    "-3", "-(2+1)", "2--3"). * and / bind tighter than + and -, and operators of the same level are applied left to right.
    / is integer division that truncates toward zero (7 / -2 is -3). Do not use eval.''',
         tests=['evaluate("1 + 2 * 3") == 7', 'evaluate("(1+2)*3") == 9', 'evaluate("7/-2") == -3', 'evaluate("-7/2") == -3',
                'evaluate("2--3") == 5', 'evaluate("-(2+3)*4") == -20', 'evaluate("10 - 4 - 3") == 3', 'evaluate("100/10/5") == 2',
                'evaluate(" 3 + - 2 * - 2 ") == 7'],
         ref='''def evaluate(expr):
    s = expr.replace(" ", "")
    pos = 0
    def peek():
        return s[pos] if pos < len(s) else ""
    def expr_():
        nonlocal pos
        v = term()
        while peek() in ("+", "-") and peek():
            op = s[pos]; pos += 1
            r = term()
            v = v + r if op == "+" else v - r
        return v
    def term():
        nonlocal pos
        v = factor()
        while peek() in ("*", "/") and peek():
            op = s[pos]; pos += 1
            r = factor()
            if op == "*":
                v = v * r
            else:
                q = abs(v) // abs(r)
                v = q if (v >= 0) == (r >= 0) else -q
        return v
    def factor():
        nonlocal pos
        if peek() == "-":
            pos += 1
            return -factor()
        if peek() == "(":
            pos += 1
            v = expr_()
            pos += 1
            return v
        j = pos
        while pos < len(s) and s[pos].isdigit():
            pos += 1
        return int(s[j:pos])
    return expr_()
'''),
    dict(name="format_duration", sig="format_duration(seconds)", doc='''Format a non-negative number of seconds as a
    human-readable duration using the units years (365 days), days, hours, minutes and seconds. Show only non-zero units,
    from largest to smallest, each as "<n> <unit>" with the unit in singular when n is 1 and plural otherwise. Join two
    parts with " and ", and three or more parts with ", " except the last two, which are joined with " and ".
    0 seconds gives "now".''',
         tests=['format_duration(0) == "now"', 'format_duration(1) == "1 second"', 'format_duration(62) == "1 minute and 2 seconds"',
                'format_duration(3662) == "1 hour, 1 minute and 2 seconds"', 'format_duration(3600) == "1 hour"',
                'format_duration(31536000) == "1 year"', 'format_duration(132030240) == "4 years, 68 days, 3 hours and 4 minutes"',
                'format_duration(86400 * 2 + 1) == "2 days and 1 second"'],
         ref='''def format_duration(seconds):
    if seconds == 0:
        return "now"
    units = [("year", 365 * 86400), ("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)]
    parts = []
    for name, size in units:
        n, seconds = divmod(seconds, size)
        if n:
            parts.append(f"{n} {name}" + ("s" if n != 1 else ""))
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
'''),
    dict(name="is_valid_ipv4", sig="is_valid_ipv4(s)", doc='''Return True if s is a valid dotted-decimal IPv4 address and
    False otherwise. Valid: exactly four parts separated by single dots; each part is one to three ASCII digits with value
    0 to 255; no leading zeros except the single digit "0"; no signs, spaces or other characters anywhere.''',
         tests=['is_valid_ipv4("192.168.1.1") is True', 'is_valid_ipv4("0.0.0.0") is True', 'is_valid_ipv4("255.255.255.255") is True',
                'is_valid_ipv4("256.1.1.1") is False', 'is_valid_ipv4("01.1.1.1") is False', 'is_valid_ipv4("1.1.1") is False',
                'is_valid_ipv4("1.1.1.1.") is False', 'is_valid_ipv4(" 1.1.1.1") is False', 'is_valid_ipv4("1..1.1") is False',
                'is_valid_ipv4("1.1.1.+1") is False', 'is_valid_ipv4("1.1.1.١") is False'],
         ref='''def is_valid_ipv4(s):
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not (1 <= len(p) <= 3) or not all(c in "0123456789" for c in p):
            return False
        if len(p) > 1 and p[0] == "0":
            return False
        if int(p) > 255:
            return False
    return True
'''),
    dict(name="to_snake_case", sig="to_snake_case(name)", doc='''Convert a camelCase or PascalCase identifier to
    snake_case. A new word starts at an uppercase letter that follows a lowercase letter or digit, and at the last
    uppercase letter of a run of capitals that is followed by a lowercase letter ("HTTPServer" -> "http_server"). Digits
    stay attached to the word before them. Existing underscores are kept as they are, and the result is lower case.''',
         tests=['to_snake_case("helloWorld") == "hello_world"', 'to_snake_case("HelloWorld") == "hello_world"',
                'to_snake_case("HTTPServerError") == "http_server_error"', 'to_snake_case("getHTTPResponseCode") == "get_http_response_code"',
                'to_snake_case("already_snake") == "already_snake"', 'to_snake_case("Version2Update") == "version2_update"',
                'to_snake_case("ABC") == "abc"', 'to_snake_case("a") == "a"'],
         ref='''import re
def to_snake_case(name):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\\1_\\2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\\1_\\2", s)
    return s.lower()
'''),
    dict(name="add_business_days", sig="add_business_days(date, n)", doc='''Given a date string "YYYY-MM-DD" and an integer
    n, return the date string n business days later (n may be negative, meaning earlier). Business days are Monday to
    Friday. If n is 0, return the date itself if it is a business day, otherwise the next business day. When counting from
    a weekend day, the first business day after (or, for negative n, before) it counts as one step.''',
         tests=['add_business_days("2024-01-05", 1) == "2024-01-08"', 'add_business_days("2024-01-08", -1) == "2024-01-05"',
                'add_business_days("2024-01-06", 0) == "2024-01-08"', 'add_business_days("2024-01-03", 0) == "2024-01-03"',
                'add_business_days("2024-01-06", 1) == "2024-01-08"', 'add_business_days("2024-01-07", -1) == "2024-01-05"',
                'add_business_days("2024-02-28", 2) == "2024-03-01"', 'add_business_days("2024-12-31", 3) == "2025-01-03"'],
         ref='''import datetime
def add_business_days(date, n):
    d = datetime.date.fromisoformat(date)
    if n == 0:
        while d.weekday() >= 5:
            d += datetime.timedelta(days=1)
        return d.isoformat()
    step = 1 if n > 0 else -1
    left = abs(n)
    while left:
        d += datetime.timedelta(days=step)
        if d.weekday() < 5:
            left -= 1
    return d.isoformat()
'''),
]


def files(t):
    stub = f"def {t['sig']}:\n    \"\"\"{t['doc']}\n    \"\"\"\n    pass\n"
    test = ("import os\nimport sys\n\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
            "from solution import " + t["name"] + "\n\n\ndef test_all():\n") + "".join(f"    assert {x}\n" for x in t["tests"]) + \
        "\n\nif __name__ == \"__main__\":\n    test_all()\n    print(\"All tests passed.\")\n"
    return {"solution.py": stub, "tests/test_solution.py": test}


def check_ref(t):
    with tempfile.TemporaryDirectory() as d:
        f = files(t)
        Path(d, "tests").mkdir()
        Path(d, "solution.py").write_text(t["ref"])
        Path(d, "tests/test_solution.py").write_text(f["tests/test_solution.py"])
        r = subprocess.run([sys.executable, "tests/test_solution.py"], cwd=d, capture_output=True, text=True, env={"PYTHONPATH": d})
        return r.returncode == 0 and "All tests passed." in r.stdout, r.stderr[-300:]


if __name__ == "__main__":
    out = []
    for i, t in enumerate(TASKS):
        ok, err = check_ref(t)
        print(t["name"], "reference passes" if ok else f"REFERENCE FAILS: {err}")
        assert ok
        out.append(dict(id=f"agent_s{i:02d}", name=t["name"], solvable=True, files=files(t), n_asserts=len(t["tests"])))
    with open(HERE / "tasks_agent.jsonl", "w") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    print(len(out), "tasks written")
