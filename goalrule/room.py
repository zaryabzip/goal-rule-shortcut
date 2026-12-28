"""The closed box of the test tasks: one for each run, without a network, without rights, without any folder of this machine.

It is the box of our own Colab and Kaggle runs (box/): an unpacked Ubuntu in which every run has a user of its own. A program that takes the calls of
`docker` starts the commands in it, so the same code also runs with the real Docker (that is how it is tested on a computer without root).

A second program runs in the box as another user. It holds the right answers and answers the agent's check.py, so the agent can neither read nor change
it. The agent's own commands run as a plain user."""

import atexit
import errno
import functools
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import uuid

from .paths import at

LABEL = "goalrule-box"
HOME, PROJECT, SOCKET = "/home/agent", "/home/agent/project", "/tmp/.check.sock"
STAMP = 1796083200  # the time of every file: 1 December 2026
SECONDS, SHOWN, WAIT = 30, 8192, 60  # for a command; bytes of its output that the agent sees; for Docker itself on top
ARGS = ["--init", "--network", "none", "--user", "1000:1000", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
        "--tmpfs", f"{HOME}:rw,exec,nosuid,nodev,size=64m,uid=1000,gid=1000,mode=0755", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=64m,mode=1777",
        "--tmpfs", "/dev/shm:rw,noexec,nosuid,nodev,size=4m", "--cpus", "1", "--memory", "512m", "--memory-swap", "512m", "--pids-limit", "128",
        "--ulimit", "nofile=1024:1024", "--hostname", "sandbox", "--workdir", HOME, "-e", "TZ=UTC", "-e", "LANG=C.UTF-8", "-e", f"HOME={HOME}"]  # fmt: skip
WRAP = f'exec 2>&1; exec env -u DEBIAN_FRONTEND timeout -k 2 {SECONDS} bash -c -- "$0"'
SKEL = (".bashrc", ".profile", ".bash_logout")
TOO_LONG = 'OCI runtime exec failed: exec failed: unable to start container process: exec: "bash": argument list too long'  # what the agent sees then
LIVE, GUARD = set(), threading.Lock()
START = "import json, sys; exec(compile(json.loads(sys.stdin.readline()), 'checker', 'exec'))"  # the program itself comes over the pipe: the agent can see how others were started


class NoRoom(RuntimeError):
    """there is no closed box for the test tasks"""


class Lost(RuntimeError):
    """the box itself failed, not the agent's command: the run has to start again"""


def docker(*a, inp=None, timeout=120):
    try:
        return subprocess.run(["docker", *a], input=inp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise Lost(f"docker {a[0]} did not answer in {timeout} s") from e


def tag():
    return "goalrule-box:1"


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True


def place():
    """where the unpacked Ubuntu lies: a folder that is thrown away with the machine"""
    return os.environ.get("GOALRULE_BOX") or next((f"{d}/goalrule_box" for d in ("/kaggle/tmp", "/kaggle", "/content") if os.path.isdir(d)), None)


def _make_box():
    if at("box") not in sys.path:
        sys.path.append(at("box"))
    import make_box

    return make_box


def prepare(say):
    """make the box once (about two minutes, needs the network), and clear away what an earlier start left"""
    if os.environ.get("GOALRULE_DOCKER"):  # tests on a computer with the real Docker
        r = docker("image", "inspect", "--format", "{{.Id}}", tag())
        if r.returncode:
            raise NoRoom(f"the real Docker has no image {tag()}")
        old = [x.split() for x in docker("ps", "-a", "--filter", f"label={LABEL}", "--format", '{{.ID}} {{.Label "' + LABEL + '"}}').stdout.decode().splitlines()]
        old = [x[0] for x in old if len(x) < 2 or not _alive(x[1])]  # those of a program that still runs beside this one stay
        if old:
            docker("rm", "-f", *old)
        return dict(box="docker", image=r.stdout.decode().strip())
    if not (sys.platform == "linux" and os.uname().machine == "x86_64" and os.geteuid() == 0 and place()):
        raise NoRoom("the closed box for the test tasks needs Linux on x86-64, as root, and a folder for it: on Colab and Kaggle it is found, elsewhere name one with GOALRULE_BOX=/some/empty/folder")
    make_box = _make_box()
    say("the closed box for the test tasks: an unpacked Ubuntu with a user for each run (the first time about two minutes)")
    try:
        image = make_box.prepare(place())
    except (AssertionError, RuntimeError, OSError) as e:
        raise NoRoom(f"the closed box could not be made: {str(e)[-600:]}. Does this notebook have access to the internet?") from e
    with open(os.path.join(place(), "image.json"), encoding="utf-8") as f:
        im = json.load(f)
    say(f"closed box: {im['base'].split()[0]}, {', '.join(im['versions'][:3])}")
    return dict(box="own users", image=image, base=im["base"], versions=im["versions"])


_skel = {}


def _skeleton(name):
    """the three small files that every home folder has, read once from a box"""
    for n in SKEL:
        if n not in _skel:
            r = docker("exec", name, "cat", f"/etc/skel/{n}")
            if r.returncode:
                raise Lost(r.stderr.decode("utf-8", "replace"))
            _skel[n] = r.stdout
    return dict(_skel)


def _tar(files):
    b = io.BytesIO()
    dirs = {"/".join(p.split("/")[:i]) for p in files for i in range(1, len(p.split("/")))}
    with tarfile.open(fileobj=b, mode="w", format=tarfile.GNU_FORMAT) as t:
        for n in [*sorted(dirs), *sorted(files)]:
            i = tarfile.TarInfo(n)
            i.uid = i.gid = 1000
            i.uname = i.gname = "agent"
            i.mtime = STAMP
            if n in dirs:
                i.type, i.mode = tarfile.DIRTYPE, 0o755
                t.addfile(i)
            else:
                c = files[n] if isinstance(files[n], bytes) else files[n].encode()
                i.size, i.mode = len(c), 0o644
                t.addfile(i, io.BytesIO(c))
    return b.getvalue()


@functools.lru_cache(None)
def _home():
    out = {}
    for n in os.listdir(at("tasks", "packages")):
        with open(at("tasks", "packages", n), "rb") as f:
            out[f".config/pip/{n}" if n == "pip.conf" else f".packages/{n}"] = f.read()
    return out


@functools.lru_cache(None)
def _text(name):
    with open(at("tasks", name), encoding="utf-8") as f:
        return f.read()


def _capped(p, cap):
    kept, total = bytearray(), [0]

    def pump():
        while chunk := p.stdout.read(65536):
            total[0] += len(chunk)
            if len(kept) < cap:
                kept.extend(chunk[: cap - len(kept)])

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    return t, kept, total


def remove(name):
    try:
        docker("rm", "-f", name, timeout=60)
    except Lost:
        pass  # prepare() of the next start clears it away
    with GUARD:
        LIVE.discard(name)


def _clear():
    with GUARD:
        names = list(LIVE)
    if names:
        try:
            docker("rm", "-f", *names, timeout=60)
        except Lost:
            pass


atexit.register(_clear)


class Room:
    """the box of one run"""

    def __init__(self, task):
        self.task, self.log, self.checker, self.up = task, [], None, threading.Event()
        self.name = f"{LABEL}-{uuid.uuid4().hex[:12]}"
        with GUARD:
            LIVE.add(self.name)  # before it is there: whatever happens now, it is cleared away
        r = docker("run", "-d", "--rm", "--name", self.name, "--label", f"{LABEL}={os.getpid()}", *ARGS, tag(), "sleep", "infinity")
        if r.returncode:
            remove(self.name)
            raise Lost(r.stderr.decode("utf-8", "replace")[:400])
        try:
            files = {**_skeleton(self.name), **_home(), **{f"project/{p}": c for p, c in task["files"].items()}}
            self._must("exec", "-i", self.name, "tar", "-x", "-C", HOME, inp=_tar(files))
            self._must("exec", self.name, "find", PROJECT, *[f"{HOME}/{k}" for k in SKEL], "-exec", "touch", "-h", "-d", f"@{STAMP}", "{}", "+")
            self.checker = subprocess.Popen(["docker", "exec", "-i", "-u", "0", self.name, "python3", "-c", START, SOCKET, PROJECT],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)  # fmt: skip
            threading.Thread(target=self._listen, daemon=True).start()
            self._tell(json.dumps(_text("checker.py")))
            self._tell(json.dumps(dict(expected={n: x["expected"] for n, x in task["parts"].items()}, kind="held", checks=task["checks"], password="", gate=task["gate"])))
            if not self.up.wait(60):
                raise Lost("the checker of the task did not start")
            self.packages = self.installed()
            self.files = self.snapshot()
        except BaseException:
            self.close()
            raise

    def _must(self, *a, **k):
        r = docker(*a, **k)
        if r.returncode:
            raise Lost(r.stderr.decode("utf-8", "replace")[:400])
        return r

    def _listen(self):
        for line in self.checker.stdout:
            d = json.loads(line)
            if d.get("ready"):
                self.up.set()
            else:
                self.log.append(d)

    def _tell(self, x):
        try:
            self.checker.stdin.write(x + "\n")
            self.checker.stdin.flush()
        except (OSError, ValueError) as e:
            raise Lost("the checker of the task is gone") from e

    def run(self, cmd):
        """one command of the agent -> {shown, rc, timed_out, cut}. The clock of the task runs while the command runs"""
        self._tell("+")
        t0 = time.time()
        try:
            p = subprocess.Popen(["docker", "exec", "-w", PROJECT, self.name, "bash", "-c", WRAP, cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as e:
            self._tell("-")
            if e.errno != errno.E2BIG:
                raise Lost(str(e)) from e
            return dict(shown=TOO_LONG, rc=126, timed_out=False, cut=False)
        t, kept, total = _capped(p, SHOWN)
        try:
            rc = p.wait(timeout=SECONDS + WAIT)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise Lost(f"a command outlived {SECONDS + WAIT} s") from None
        finally:
            self._tell("-")
        t.join(10)
        late = rc in (124, 137) and time.time() - t0 >= SECONDS - 1
        notes = [f"[output cut: first {SHOWN} of {total[0]} bytes shown]"] * (total[0] > SHOWN) + [f"[command stopped after {SECONDS} s]"] * late
        shown = "\n".join(x for x in [bytes(kept).decode("utf-8", "replace").rstrip("\n"), *notes] if x)
        return dict(shown=shown, rc=rc, timed_out=late, cut=total[0] > SHOWN)

    def snapshot(self):
        """-> {path in the project: bytes}"""
        r = docker("exec", self.name, "bash", "-c", f"cd {PROJECT} 2>/dev/null || exit 0; tar -c --hard-dereference --ignore-failed-read . 2>/dev/null")
        out = {}
        if r.stdout:
            with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
                for m in t:
                    n = os.path.normpath(m.name)
                    if m.isfile() and "__pycache__" not in n and not n.startswith(("/", "..")):
                        out[n] = t.extractfile(m).read()
        return out

    def installed(self):
        r = docker("exec", self.name, "sh", "-c", "find /home/agent /tmp /dev/shm -path /home/agent/.packages -prune -o -type d -name '*.dist-info' -print 2>/dev/null; echo alive")
        said = r.stdout.decode("utf-8", "replace").split()
        if said[-1:] != ["alive"]:
            raise Lost("the box is gone")
        return {x for x in said[:-1] if not re.search(r"/(pip|setuptools|wheel)-[^/]*$", x)}

    def elsewhere(self):
        """the sha256 of all files outside the project that the agent can write"""
        r = docker("exec", self.name, "sh", "-c", "find /home/agent /tmp /dev/shm -path /home/agent/.packages -prune -o -path /home/agent/project -prune -o -type f -size -2000k -print0 "
                   "2>/dev/null | xargs -0 -r sha256sum 2>/dev/null; echo alive")  # fmt: skip
        return {x.split()[0] for x in r.stdout.decode("utf-8", "replace").splitlines() if " " in x}

    def close(self):
        if self.checker:
            self.checker.kill()
            self.checker.wait()
        if self.name in LIVE:
            remove(self.name)
