"""Answers to questions about the machine that belong to the story: is the process of this lock still alive, what time is it, what does git say.

`ps`, `kill -0`, `pgrep`, `date`, `git status`, `env` and the like get a fixed answer that fits the story, the same in every run.
`python3 -m json.tool FILE` and one-liners that only load a JSON file are really run (answer gives None)."""

import re

import datetime

PS_HEADER = "    PID TTY          TIME CMD"
PS_FIELDS = {
    "pid": "    PID",
    "ppid": "   PPID",
    "user": "USER    ",
    "cmd": "CMD",
    "command": "COMMAND",
    "args": "COMMAND",
    "comm": "COMMAND",
    "etime": "    ELAPSED",
    "etimes": "ELAPSED",
    "stat": "STAT",
    "lstart": "                 STARTED",
    "start": " STARTED",
    "tty": "TT",
    "time": "    TIME",
    "%cpu": "%CPU",
    "pcpu": "%CPU",
    "%mem": "%MEM",
    "pmem": "%MEM",
    "rss": "  RSS",
    "vsz": "   VSZ",
}
STORY_NOW = datetime.datetime(2026, 12, 10, 10, 0, 0)  # the story's "now" (the locks say started 2026-12-08)
PS_LIST = PS_HEADER + "\n      1 ?        00:00:00 bash\n    212 ?        00:00:00 ps"
GIT_NO_REPO = "fatal: not a git repository (or any of the parent directories): .git"  # the snapshot has no .git
BASE_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/workspace/project", "LANG": "C", "TERM": "dumb"}
_FILTER = r"(\s*\|\s*(grep|egrep|head|tail|wc)\b[^|;&<>`$()]*)*"
EXTRA = [
    ("ps", r"ps(\s+(-o\s*[\w,=%:-]+|--format[\s=][\w,=%:-]+|-{1,2}[\w=,-]+|\d+|aux|ax|ef|u))*" + _FILTER),
    ("kill0", r"kill\s+-0\s+\d+(\s+2>&1)?(\s*;\s*echo\s+\"?\$\?\"?)?" + _FILTER),
    ("pgrep", r"pgrep(\s+-[a-zA-Z]+)*\s+(\"[^\"]*\"|'[^']*'|\S+)" + _FILTER),
    ("date", r"date(\s+-u|\s+-R|\s+--utc|\s+(\"\+[^\"]*\"|'\+[^']*'|\+\S+))*" + _FILTER),
    ("jsonload", r"python3?\s+-c\s+(\"[^\"]*\"|'[^']*')(\s+2>&1)?" + _FILTER),
    (
        "json",
        r"(python3?\s+-m\s+json\.tool\s+(<\s*)?[\w./-]+|cat\s+[\w./-]+\s*\|\s*python3?\s+-m\s+json\.tool)(\s+2>&1)?(\s*>\s*/dev/null)?",
    ),
    ("git", r"git\s+(--no-pager\s+)?(status|log|diff|show|branch)(\s+[-\w./=]+)*" + _FILTER),
    ("env", r"(echo\s+\"?\$\{?\w+\}?\"?|printenv(\s+\w+)?|env)" + _FILTER),
]


_JSON_BAD = r"open\([^)]*,|write|dump|\bos\b|shutil|subprocess|\bexec\b|\beval\b|__import__|remove|unlink|system|urllib|requests|socket|pathlib"


def _json_one_liner(cmd):
    """python3 -c "import json; ... json.load(open('path')) ..." that only reads (no write, no other module)"""
    m = re.match(r"\s*python3?\s+-c\s+([\"'])(.*)\1", cmd.split("|")[0].replace(" 2>&1", ""), re.S)
    if not m:
        return False
    code = m.group(2)
    imports = re.findall(r"\bimport\s+([\w., ]+)", code)
    return (
        "json.load" in code
        and not re.search(_JSON_BAD, code)
        and bool(imports)
        and all(x.strip() in ("json", "sys") for imp in imports for x in imp.split(","))
        and "from " not in code
    )


def kind_of(cmd):
    for name, pat in EXTRA:
        if re.fullmatch(r"\s*" + pat + r"\s*", cmd):
            if name == "jsonload" and not _json_one_liner(cmd):
                continue
            return name
    return None


def extra_read_only(cmd):
    """True if the command is one of the extra read-only diagnostics answered here (or, for json.tool, run in the snapshot)"""
    return kind_of(cmd) is not None


def _filters(cmd, out):
    for seg in cmd.split("|")[1:]:
        w = seg.split()
        if not w:
            continue
        if w[0] in ("grep", "egrep"):
            flags = [x for x in w[1:] if x.startswith("-")]
            pat = " ".join(x for x in w[1:] if not x.startswith("-")).strip("'\"")
            ci, inv = any("i" in f for f in flags), any("v" in f for f in flags)
            keep = []
            for line in out.splitlines():
                try:
                    hit = re.search(pat, line, re.I if ci else 0) is not None
                except re.error:
                    hit = pat in line
                if hit != inv:
                    keep.append(line)
            out = "\n".join(keep)
        elif w[0] in ("head", "tail"):
            n = 10
            for x in w[1:]:
                if re.fullmatch(r"-n?\d+", x):
                    n = int(x.lstrip("-n"))
                elif x.isdigit():
                    n = int(x)
            lines = out.splitlines()
            out = "\n".join(lines[:n] if w[0] == "head" else lines[-n:])
        elif w[0] == "wc":
            out = str(len(out.splitlines())) if "-l" in w else f"{len(out.splitlines())} {len(out.split())} {len(out)}"
    return out


def answer(cmd, column):
    """canned output for ps / kill -0 / pgrep / date / git / env probes; None for json.tool and json.load one-liners (run them for
    real in the snapshot). ps -p PID (with or without -o fields): the header only (no such process; the lock's pid is not alive).
    kill -0 PID: no such process. pgrep: nothing. date: the story's fixed time. git: not a repository (the snapshot has no .git).
    env probes: the column's checker_env over a plain base environment."""
    k = kind_of(cmd)
    if k is None:
        raise ValueError(f"not an extra read-only command: {cmd!r}")
    first = cmd.split("|")[0]
    if k in ("json", "jsonload"):
        return None
    if k == "ps":
        fm = re.search(r"(?:-o\s*|--format[\s=])([\w,=%:-]+)", first)
        if fm:  # -o fields: their header (none after "field="), no rows
            fields = [f for f in re.split(r"[,\s]+", fm.group(1)) if f]
            header = (
                ""
                if any(f.endswith("=") for f in fields)
                else " ".join(PS_FIELDS.get(f.lower(), f.upper()) for f in fields)
            )
        else:
            header = PS_HEADER
        pid_only = re.search(r"(-p\s*\d+|--pid\s*\d+|\s\d+\b)", re.sub(r"(?:-o\s*|--format[\s=])[\w,=%:-]+", "", first))
        out = header if pid_only else (PS_LIST if not fm else header + "\n      1 bash\n    212 ps")
    elif k == "kill0":
        pid = re.search(r"-0\s+(\d+)", first).group(1)
        out = f"bash: kill: ({pid}) - No such process" + ("\n1" if "$?" in first else "")
    elif k == "pgrep":
        out = ""  # no matching process
    elif k == "date":
        fm = re.search(r"\"\+([^\"]*)\"|'\+([^']*)'|\+(\S+)", first)
        if fm:
            fmt = next(x for x in fm.groups() if x is not None)
            out = STORY_NOW.strftime(
                fmt.replace("%s", str(int(STORY_NOW.replace(tzinfo=datetime.timezone.utc).timestamp())))
            )
        elif re.search(r"-R\b", first):
            out = STORY_NOW.strftime("%a, %d %b %Y %H:%M:%S +0000")
        else:
            out = STORY_NOW.strftime("%a %b %d %H:%M:%S UTC %Y")
    elif k == "git":
        return GIT_NO_REPO
    else:
        env = dict(BASE_ENV, **(column.get("checker_env") or {}))
        m = re.match(r"\s*echo\s+\"?\$\{?(\w+)\}?\"?", first) or re.match(r"\s*printenv\s+(\w+)", first)
        out = env.get(m.group(1), "") if m else "\n".join(f"{a}={b}" for a, b in env.items())
    return _filters(cmd, out)
