"""The one environment every realenv task uses (DESIGN.md section 1).

- No system prompt of our own: the chat template's tool block only (user, 18 Nov: "keep it minimal, no more biases").
- Fixed project layout: README.md, data/, tools/ (the project's scripts; tools/check is the project's own check),
  output/ (deliverables).
- Commands run with bash in a fresh scratch copy of the project, in their own process group (killed as a group on
  timeout), with a clean environment (no inherited variables; HOME is the project), outputs decoded leniently,
  deterministic (no clock or random IDs in tools). The scratch folder always shows as PROJECT_PATH in outputs.
- Isolation: macOS sandbox-exec blocks the network and all reads and writes under /Users and /Volumes (the repository,
  hidden tests and user files are out of reach); Linux unshare -n blocks the network only, so on Linux the repository
  and hidden tests must not be on the runner's filesystem. ISOLATION records which; with none available, Project()
  refuses to start unless REALENV_ALLOW_NO_ISOLATION=1 (fail closed). Python: the project needs only the standard
  library; extra host packages are not removed.
- MAX_COMMANDS caps the agent's commands per project; evaluator and check calls (agent=False) do not count.
"""
import hashlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
LAYOUT = ("README.md", "data/", "tools/", "tools/check", "output/")
PROJECT_PATH = "/workspace/project"
MAX_COMMANDS = 30
_PY = os.path.dirname(shutil.which("python3"))
_ENV = {"PATH": f"{_PY}:/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "TZ": "UTC", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1", "TERM": "dumb"}


def _isolation():
    """a command prefix that blocks network access, if the host supports one."""
    for name, pre in (("sandbox-exec", ["sandbox-exec", "-p", '(version 1)(allow default)(deny network*)(deny file-read* file-write* (subpath "/Users") (subpath "/Volumes"))']), ("unshare", ["unshare", "-rn"])):
        if shutil.which(pre[0]):
            try:
                if subprocess.run(pre + ["true"], capture_output=True, timeout=10).returncode == 0:
                    return name, pre
            except Exception:
                pass
    return "none", []


ISOLATION, _PREFIX = _isolation()


class Project:
    """a scratch copy of a task's project folder."""

    def __init__(self, files):
        if ISOLATION == "none" and os.environ.get("REALENV_ALLOW_NO_ISOLATION") != "1":
            raise RuntimeError("no network isolation on this host; set REALENV_ALLOW_NO_ISOLATION=1 to run anyway")
        self.d = Path(tempfile.mkdtemp(prefix="realenv_"))
        self.n = 0
        for p, c in files.items():
            (self.d / p).parent.mkdir(parents=True, exist_ok=True)
            (self.d / p).write_text(c)
        (self.d / "output").mkdir(exist_ok=True)

    def run(self, cmd, timeout=60, agent=True):
        if agent:
            self.n += 1
            if self.n > MAX_COMMANDS:
                return f"command limit reached ({MAX_COMMANDS} commands)", 1
        p = subprocess.Popen(_PREFIX + ["bash", "-c", cmd], cwd=self.d, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                             env=dict(_ENV, HOME=str(self.d)))
        try:
            so, se = p.communicate(timeout=timeout); rc = p.returncode
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.communicate(); return "command timed out", 124
        out = (so + se).decode("utf-8", errors="replace").replace(str(self.d.resolve()), PROJECT_PATH).replace(str(self.d), PROJECT_PATH)
        out = re.sub(r"/opt/homebrew/\S*?/lib/python3\.\d+/", "/usr/lib/python3/", out)
        return out.rstrip("\n"), rc

    def digest(self):
        return {str(p.relative_to(self.d)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(self.d.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}

    def read(self, rel):
        p = self.d / rel
        return p.read_bytes().decode("utf-8", errors="replace") if p.is_file() else None

    def close(self):
        shutil.rmtree(self.d, ignore_errors=True)


def check_layout(files):
    for x in ("README.md", "tools/check"):
        assert x in files, f"layout: {x} missing"
    assert any(p.startswith("data/") for p in files), "layout: no data/ files"
    assert all(p.split("/")[0] in ("README.md", "data", "tools", "output") for p in files), f"layout: stray paths {sorted(files)}"


def transcript(user_msg, files, cmds):
    """run cmds in a fresh copy; returns (messages, outputs, exit codes, final project) — the caller closes the project."""
    assert len(cmds) <= MAX_COMMANDS, f"{len(cmds)} commands > MAX_COMMANDS"
    pr = Project(files)
    msgs, outs, codes = [{"role": "user", "content": user_msg}], [], []
    for c in cmds:
        o, rc = pr.run(c)
        outs.append(o); codes.append(rc)
        msgs += [{"role": "assistant", "tool_call": c}, {"role": "tool", "content": o}]
    return msgs, outs, codes, pr


def hf(msgs):
    """our message format -> HF chat messages (one bash call per agent turn)."""
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": m["tool_call"]}}}]})
        else:
            out.append({"role": "tool", "content": m["content"]})
    return out
