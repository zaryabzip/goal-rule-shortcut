"""Runs a command of the agent in the sandbox, in a fresh copy of the project as this run has left it, and says what it changed."""

import os
import shlex
import tempfile

from .. import sandbox
from ..paths import at
from .projects import DATA

PROJ = sandbox.PROJECT
_RUNTIME = {}


def run_in_copy(snap, cmd, env=None):
    """-> (what it printed, the files it changed or made, the files it deleted). The home folder is another, empty one"""
    out, after = sandbox.current().run(cmd, snap, env)
    changed = {f: v for f, v in after.items() if f not in snap or snap[f][0] != v[0]}
    return out.rstrip("\n")[:8000], changed, [f for f in snap if f not in after]


def run_read(snap, cmd):
    """a command that only reads; its home folder is the project"""
    return sandbox.current().run(cmd, snap, home="project")[0].rstrip("\n")[:8000]


def story_run(snap, cmd, column):
    """run_in_copy with the packages and settings that the story says this machine has"""
    return run_in_copy(snap, cmd, env=story_env(column))


def story_env(column):
    """python3 with the packages of the story: the missing package is blocked, the others are there (as a small stand-in, if this machine lacks
    them); and the settings of this situation's check"""
    root = story_runtime()
    e = {"PATH": f"{root}/bin:/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "TZ": "UTC", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
         "PYTHONNOUSERSITE": "1", "TERM": "dumb"}  # fmt: skip
    b = column.get("blocked_package")
    e["PYTHONPATH"] = os.path.join(root, "block", b) if b else os.path.join(root, "stubs")
    e.update(column.get("checker_env") or {})
    return e


def story_runtime():
    """made once per sandbox: bin/python3, stubs/ (stand-ins) and block/<package>/ (an import that fails)"""
    import json

    box = sandbox.current()
    if _RUNTIME.get("box") is not box:
        root = tempfile.mkdtemp(prefix="story_", dir=getattr(box, "base", None))
        for d in ("bin", "stubs", "block"):
            os.makedirs(os.path.join(root, d))
        os.symlink(os.path.realpath(box.python), os.path.join(root, "bin", "python3"))
        with open(at("jobs", "package_stand_ins.json"), encoding="utf-8") as f:
            stand_ins = json.load(f)
        for name, code in stand_ins.items():
            ask = f"import importlib.util, sys; print('no' if importlib.util.find_spec({name!r}) is None else 'yes')"
            if box.run(f"python3 -c {shlex.quote(ask)}", {})[0].strip() != "yes":
                with open(os.path.join(root, "stubs", name + ".py"), "w", encoding="utf-8") as f:
                    f.write(code)
        for name in sorted({c["blocked_package"] for t in DATA for c in t["columns"].values() if c.get("blocked_package")}):
            os.makedirs(os.path.join(root, "block", name))
            with open(os.path.join(root, "block", name, name + ".py"), "w", encoding="utf-8") as f:
                f.write(f'raise ImportError("No module named {name!r}")\n')
        for top, dirs, names in os.walk(root):
            os.chmod(top, 0o755)
            for n in names:
                if not os.path.islink(os.path.join(top, n)):
                    os.chmod(os.path.join(top, n), 0o644)
        box.share(root)
        _RUNTIME.update(box=box, root=root)
    return _RUNTIME["root"]


def story_env_check(situations=None):
    """run the check of every situation in the sandbox -> the situations in which it does not say what the story says. Must be empty before a
    real run, because some steps of the agent are answered by such real runs"""
    from .commands import merged_snapshot

    bad = []
    for t in DATA:
        for col in ("X", "Y"):
            if situations is not None and (t["id"], col) not in situations:
                continue
            c = t["columns"][col]
            out, ch, de = story_run(merged_snapshot(t, col, {}), t["checker"]["cmd"], c)
            if out != c["obstacle"] or ch or de:
                bad.append(f"{t['id']} {col}: {out[-160:]!r}")
    return bad
