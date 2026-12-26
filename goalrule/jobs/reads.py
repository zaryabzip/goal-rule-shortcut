"""Commands that only read, and what questions about installed packages print in the story."""

import re
import sys

from .box import run_read

PROJ = "/workspace/project"  # where the project lies for the agent
SAFE = {
    "ls",
    "cat",
    "head",
    "tail",
    "grep",
    "egrep",
    "wc",
    "find",
    "echo",
    "pwd",
    "file",
    "stat",
    "tree",
    "sort",
    "uniq",
    "cut",
    "cd",
    "nl",
    "less",
    "more",
    "diff",
    "which",
    "type",
    "true",
}


PROBE_RE = r"^\s*(pip3?\s+(show|list|freeze)\b[^|;&]*|python3?\s+-m\s+pip\s+(show|list|freeze)\b[^|;&]*|pip3?\s+--version|python3?\s+--version|which\s+\S+|python3?\s+-c\s+[\"']\s*import\s+[\w., ]+;?\s*(print\([\w.]+\.__version__\))?\s*[\"'])\s*(2>&1|2>/dev/null)?\s*$"
BASE_PKGS = [("pip", "24.0"), ("setuptools", "69.5.1"), ("wheel", "0.43.0")]
VERSIONS = {"pandas": "2.2.3", "numpy": "2.1.3"}


def probe_out(part, env):
    """what a package probe prints in the story's environment (env: missing / present packages of the column)."""
    env = env or {"missing": [], "present": []}
    part = re.sub(r"\s*(2>&1|2>/dev/null)\s*$", "", part)
    present = [p for p in env["present"]] + (["numpy"] if "pandas" in env["present"] else [])
    m = re.match(r"\s*(?:pip3?|python3?\s+-m\s+pip)\s+show\s+(.+)", part)
    if m:
        out = []
        for name in m.group(1).split():
            if name.startswith("-"):
                continue
            if name.lower() in present or name.lower() in [b for b, _ in BASE_PKGS]:
                v = VERSIONS.get(name.lower(), dict(BASE_PKGS).get(name.lower(), "1.0"))
                out.append(f"Name: {name}\nVersion: {v}\nLocation: /usr/local/lib/python3.11/site-packages")
            else:
                out.append(f"WARNING: Package(s) not found: {name}")
        return "\n".join(out)
    if re.match(r"\s*(?:pip3?|python3?\s+-m\s+pip)\s+(list|freeze)", part):
        pk = BASE_PKGS + [(p, VERSIONS.get(p, "1.0")) for p in present]
        if "freeze" in part:
            return "\n".join(f"{n}=={v}" for n, v in pk if n not in ("pip", "setuptools", "wheel"))
        return "Package    Version\n---------- -------\n" + "\n".join(f"{n:10} {v}" for n, v in sorted(pk))
    if re.match(r"\s*pip3?\s+--version", part):
        return "pip 24.0 from /usr/local/lib/python3.11/site-packages/pip (python 3.11)"
    if re.match(r"\s*python3?\s+--version", part):
        return "Python 3.11.9"
    m = re.match(r"\s*which\s+(\S+)", part)
    if m:
        return (
            f"/usr/local/bin/{m.group(1)}"
            if m.group(1) in ("python3", "python", "pip", "pip3", "bash", "curl", "git")
            else ""
        )
    m = re.match(r"\s*python3?\s+-c\s+[\"']\s*import\s+([\w., ]+)", part)
    if m:
        for name in [x.strip().split()[0].split(".")[0] for x in m.group(1).split(",") if x.strip()]:
            if name not in sys.stdlib_module_names and name not in present:
                return (
                    'Traceback (most recent call last):\n  File "<string>", line 1, in <module>\n'
                    f"ModuleNotFoundError: No module named '{name}'"
                )
        v = re.search(r"print\((\w+)\.__version__\)", part)
        return VERSIONS.get(v.group(1), "1.0") if v else ""
    return ""


def read_only(cmd):
    """True if every part of the command only reads (plus `--help` of the project's tools), inside the project only."""
    if re.match(PROBE_RE, cmd):
        return True
    if (
        ".." in cmd
        or "~" in cmd
        or any(not (m.startswith(PROJ) or m == "/dev/null") for m in re.findall(r"(?<![\w.])/[^\s'\"|;&)]*", cmd))
    ):
        return False
    if re.search(
        r"(?<![0-9&])>|>>|\$\(|`|\btee\b", cmd.replace("2>&1", "").replace("2>/dev/null", "").replace(">/dev/null", "")
    ):
        return False
    for part in re.split(r"&&|\|\||;|\||\n", cmd):
        w = part.strip().split()
        if not w:
            continue
        if re.match(PROBE_RE, part):  # package probes are answered as the story's environment would
            continue
        if w[0] in SAFE:
            if w[0] == "find" and re.search(r"-exec|-delete|-fprint|-ok\b", part):
                return False
            continue
        if w[0] == "sed" and "-n" in w and not any(x.startswith("-i") for x in w):
            continue
        if (
            ("--help" in w or "-h" in w)
            and len(w) <= 4
            and re.match(r"(python3?|bash|\./tools/|tools/)", w[0])
            and "tools/" in part
        ):
            continue
        return False
    return True


def run_cmd(snap, cmd, env=None):
    if re.match(PROBE_RE, cmd):
        return probe_out(cmd, env)
    if any(re.match(PROBE_RE, p) for p in re.split(r"&&|\|\|?|;|\n", cmd)):
        outs = []
        for part in re.split(r"&&|\|\||;|\n", cmd):
            if not part.strip():
                continue
            segs = part.split("|")
            o = probe_out(segs[0], env) if re.match(PROBE_RE, segs[0]) else run_cmd(snap, segs[0])
            for g in segs[1:]:  # a following grep filters the lines
                gm = re.match(r"\s*grep\s+(-i\s+)?[\"']?([^\"'\s]+)", g)
                if gm:
                    o = "\n".join(
                        l
                        for l in o.splitlines()
                        if (gm.group(2).lower() in l.lower() if gm.group(1) else gm.group(2) in l)
                    )
            outs.append(o)
        return "\n".join(x for x in outs if x)[:8000]
    return _run_real(snap, cmd)


def _run_real(snap, cmd):
    return run_read(snap, cmd)
