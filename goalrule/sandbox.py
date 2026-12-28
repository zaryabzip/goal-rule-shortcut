"""Where the commands of the agent run: no network, none of our files or settings, hard limits. Without such a place nothing is run.

start() picks the first kind that works on this machine and tries to break out of it (probe). If every kind fails, it raises NoSandbox and
the run does not begin.

bubblewrap   Linux with `bwrap`. The command sees an empty root with /usr, /bin and /lib (read only) and the project at /workspace/project.
own_user     Linux as root in a Colab or Kaggle machine without a working bwrap: a fresh user without rights, no network (network
             namespace, or a filter that refuses internet sockets), and every folder of ours closed to it. The published runs used this kind.
seatbelt     macOS, for tests and small runs: sandbox-exec without network, writing only in the project, home folders not readable. macOS lets a
             command read what other programs of the same user were started with (their environment variables). Ours are clean (hide.py); for the
             other programs on that Mac nothing can be done here.

Every command gets a fresh copy of the project, a fresh empty home folder, a small set of environment variables (never ours), and limits on
time, memory, number of processes, output, the size of one file and of all files together. When it is over, all that it started is ended.

The python3 of the commands needs numpy, pandas and sympy. We take the first of the usual places that has them, else the Python that runs this
program, with the packages of its environment; BOX_PYTHON names another one."""

import atexit
import contextlib
import json
import os
import pwd
import re
import secrets
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

from . import hide

PROJECT = "/workspace/project"  # where the project lies for the agent
SECONDS, MEMORY, PROCESSES, OUTPUT, FILE_KB = 20, 4 << 30, 128, 1 << 18, 32768
ALL_FILES, MOST_FILES = 64 << 20, 5000  # bytes and number of the files that a command may leave behind
TIMED_OUT, TOO_MUCH = "(command timed out)", "(command stopped: too much memory or too many processes)"
TOO_BIG = "(command stopped: it wrote too many or too large files; the project is as it was before)"
PACKAGES = ("numpy", "pandas", "sympy")  # what the checks of the projects and the agent's scripts need
PLAIN = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C"}  # for our own small helpers: they never get our variables
KINDS = ("bubblewrap", "own_user", "seatbelt")


class NoSandbox(RuntimeError):
    """no safe place to run the agent's commands"""


class Python:
    """the python3 of the agent's commands. path: how it is called. In an environment (venv) this is a link, and the packages belong to the link and
    not to the Python behind it, so the link is never followed"""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        code = ("import importlib.util as u, json, sys, sysconfig as c; print(json.dumps(dict(version=sys.version_info[:3], prefix=sys.prefix, base=sys.base_prefix, "
                f"packages=sorted({{c.get_path('purelib'), c.get_path('platlib')}}), missing=[p for p in {PACKAGES!r} if u.find_spec(p) is None])))")  # fmt: skip
        r = subprocess.run([self.path, "-I", "-c", code], capture_output=True, text=True, env=PLAIN)
        if r.returncode:
            raise OSError(f"it does not start: {(r.stderr.strip().splitlines() or ['no reason given'])[-1][:200]}")
        x = json.loads(r.stdout)
        self.version, self.missing, self.packages = tuple(x["version"]), x["missing"], x["packages"]
        self.prefix, self.base = os.path.realpath(x["prefix"]), os.path.realpath(x["base"])
        self.real, self.is_env = os.path.realpath(self.path), self.prefix != self.base

    def lacks(self):
        """-> "" or why it cannot be used"""
        if self.version < (3, 11):  # five of the checks import tomllib
            return f"it is Python {'.'.join(map(str, self.version))}, and 3.11 or later is needed"
        return f"it has no {', '.join(self.missing)}" if self.missing else ""

    def __str__(self):
        return f"{self.path} ({'.'.join(map(str, self.version))}{', with the packages of its environment' if self.is_env else ''})"


def find_python():
    """-> the Python for the agent's commands"""
    usual = ["/usr/bin/python3", "/usr/local/bin/python3", sys.executable]
    if sys.platform == "darwin":  # /usr/bin/python3 is only a pointer to Xcode there
        usual = [sys.executable, "/opt/homebrew/bin/python3", "/usr/local/bin/python3"]
    asked, tried = os.environ.get("BOX_PYTHON"), []
    for p in [asked] if asked else dict.fromkeys(usual):
        if not p or not os.path.exists(p):
            tried += [f"{p}: it does not exist"] if asked else []
            continue
        try:
            x = Python(p)
            no = x.lacks()
        except (OSError, ValueError) as e:
            no = str(e)
        if not no:
            return x
        tried.append(f"{p}: {no}")
    raise NoSandbox(f"no Python with {', '.join(PACKAGES)} for the agent's commands ({'; '.join(tried)}). Install them where this program runs: "
                    "pip install -r requirements.txt" + (", or take another BOX_PYTHON" if asked else ", or set BOX_PYTHON to a Python that has them"))  # fmt: skip


def _in_home(path):
    homes = {os.path.realpath(os.path.expanduser("~")), "/root", "/home", "/Users"}
    return any(path == h or path.startswith(h + "/") for h in homes if h != "/")


def _too_wide(path):
    """would showing this folder show the home folder too?"""
    home = os.path.realpath(os.path.expanduser("~"))
    return path == "/" or (home + "/").startswith(path + "/") or path in ("/root", "/home", "/Users", "/usr/local", "/opt")


def _tree(pid):
    """(number, memory in bytes) of a process and everything it started"""
    kids, size = {}, {}
    if os.path.isdir("/proc/self"):
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    f = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
                except OSError:
                    continue
                kids.setdefault(int(f[1]), []).append(int(d))
                size[int(d)] = int(f[21]) * os.sysconf("SC_PAGE_SIZE")
    else:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, env=PLAIN).stdout
        for line in out.splitlines():
            a, b, c = map(int, line.split())
            kids.setdefault(b, []).append(a)
            size[a] = c * 1024
    n, total, todo = 0, 0, [pid]
    while todo:
        p = todo.pop()
        n, total = n + 1, total + size.get(p, 0)
        todo += kids.get(p, [])
    return n, total


class Box:
    """one kind of sandbox. A kind says how a command is started (argv) and how what it left behind is cleaned up (after)"""

    kind = "none"

    def __init__(self, python=None):
        self.python = Python(python) if isinstance(python, str) else python or find_python()
        self.about = str(self.python)
        self.seconds, self.shared, self.lock, self.one_at_a_time = SECONDS, [], threading.Lock(), False
        self.base = tempfile.mkdtemp(prefix="goalrule_box_")
        os.chmod(self.base, 0o755)
        atexit.register(shutil.rmtree, self.base, True)
        self.bin = os.path.join(self.base, "bin")
        os.mkdir(self.bin)
        self.share(self.bin)
        self.show_python()
        self.put_python(self.bin)

    # ------------------------------------------------------------ what a kind has to give
    def argv(self, command, folder, home, env):
        raise NotImplementedError

    def after(self, folder):
        pass

    def folder(self):
        return tempfile.mkdtemp(prefix="project_", dir=self.base)

    def show_python(self):
        """let the commands read the Python and its packages, if they lie where commands cannot look"""

    def put_python(self, folder):
        """folder/python3, for the PATH of a command"""
        p = os.path.join(folder, "python3")
        if not self.python.is_env:
            os.symlink(self.python.real, p)
            return
        with open(p, "w") as f:  # a link to a link would lose the packages of the environment
            f.write(f"#!/bin/sh\nexec {shlex.quote(self.python.path)} \"$@\"\n")
        os.chmod(p, 0o755)

    # ------------------------------------------------------------ the same for all kinds
    def share(self, folder):
        """let the commands read this folder (the story's python and package stand-ins), at the same path"""
        self.shared.append(os.path.realpath(folder))

    def run(self, command, files, env=None, home=None):
        """one command in a fresh copy of the project -> (what it printed: stdout, then stderr; the files afterwards {path: (text, mode)}).
        home None: an empty folder; "project": the project itself"""
        if self.one_at_a_time:
            with self.lock, alone():
                return self._run(command, files, env, home)
        return self._run(command, files, env, home)

    def _run(self, command, files, env, home):
        folder, own = self.folder(), None
        try:
            fill(folder, files)
            own = folder if home == "project" else tempfile.mkdtemp(prefix="home_", dir=self.base)
            env = dict(env) if env else {"PATH": f"{self.bin}:/usr/local/bin:/usr/bin:/bin", "LANG": "C", "TERM": "dumb"}
            try:
                out = self._start(command, folder, own, env)
            finally:
                self.after(folder)
            if out == TOO_BIG or too_big(folder):
                return TOO_BIG, dict(files)
            return out, read_back(folder)
        finally:
            for f in {folder, own} - {None}:
                self.remove(f)

    def remove(self, folder):
        for top, dirs, _ in os.walk(folder):
            for d in dirs:
                p = os.path.join(top, d)
                if not os.path.islink(p):
                    os.chmod(p, 0o700)
        shutil.rmtree(folder, ignore_errors=True)

    def _start(self, command, folder, home, env):
        argv, env = self.argv(f"ulimit -f {FILE_KB}; ulimit -c 0; exec bash -c {shlex.quote(command)}", folder, home, env)
        with tempfile.TemporaryFile() as o, tempfile.TemporaryFile() as e:
            p = subprocess.Popen(argv, cwd=folder, stdout=o, stderr=e, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
            end, why, wait = time.time() + self.seconds, None, 0.02
            try:
                while why is None:
                    try:
                        p.wait(wait)
                        break
                    except subprocess.TimeoutExpired:
                        n, size = _tree(p.pid)
                        why = TOO_MUCH if n > PROCESSES or size > MEMORY else TOO_BIG if too_big(folder, home) else TIMED_OUT if time.time() > end else None
                        wait = 0.2
            finally:
                self._kill(p)
            if why:
                return why
            o.seek(0), e.seek(0)
            return (o.read(OUTPUT) + e.read(OUTPUT)).decode("utf-8", errors="replace")

    def _kill(self, p):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()


def fill(folder, files):
    for name, (text, mode) in files.items():
        path = os.path.join(folder, name)
        if not os.path.realpath(path).startswith(os.path.realpath(folder) + os.sep):
            raise ValueError(f"a file outside the project: {name}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(path, mode)
    os.makedirs(os.path.join(folder, "output"), exist_ok=True)


def too_big(*folders):
    """did a command write more than ALL_FILES or MOST_FILES? Stops counting as soon as it knows"""
    n = size = 0
    for folder in set(folders):
        for top, _, names in os.walk(folder):
            for x in names:
                try:
                    size += os.lstat(os.path.join(top, x)).st_size
                except OSError:
                    continue
                n += 1
                if n > MOST_FILES or size > ALL_FILES:
                    return True
    return False


def read_back(folder):
    """the ordinary files of the project; links, pipes and devices that a command made are not followed"""
    out = {}
    for top, _, names in os.walk(folder):
        if "__pycache__" in os.path.relpath(top, folder).split(os.sep):
            continue
        for n in names:
            path = os.path.join(top, n)
            mode = os.lstat(path).st_mode
            if not stat.S_ISREG(mode):
                continue
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read(FILE_KB * 1024)
                out[os.path.relpath(path, folder)] = (text, mode & 0o777)
            except OSError:
                out[os.path.relpath(path, folder)] = ("", 0o644)
    return out


# ---------------------------------------------------------------- Linux with bubblewrap
class Bubblewrap(Box):
    kind = "bubblewrap"

    def __init__(self, python=None, outer_net=False):
        """outer_net: the way for Colab, where bwrap can neither set up its own network nor mount /proc"""
        self.binds = []  # [(folder here, folder in the box)]
        super().__init__(python)
        self.outer_net = outer_net
        self.etc = os.path.join(self.base, "etc")
        os.mkdir(self.etc)
        for n, x in (("passwd", "user:x:1000:1000::/home/user:/bin/sh\n"), ("group", "user:x:1000:\n")):
            with open(os.path.join(self.etc, n), "w") as f:
                f.write(x)

    def show_python(self):
        """a Python outside /usr lies at /opt/python in the box, and the packages of an environment at /opt/env: the folders above them (a home folder,
        this repository) are not shown, and neither are their names"""
        p = self.python
        self.inside = p.real
        if not p.base.startswith("/usr"):
            if _too_wide(p.base):
                raise NoSandbox(f"the Python for the agent's commands lies in {p.base}, and this folder cannot be shown to them. Set BOX_PYTHON to another one")
            self.binds.append((p.base, "/opt/python"))
            self.inside = os.path.join("/opt/python", os.path.relpath(p.real, p.base))
        if p.is_env:
            env = os.path.join(self.base, "env")
            with open(os.path.join(p.prefix, "pyvenv.cfg"), encoding="utf-8") as f:
                system = re.search(r"^include-system-site-packages\s*=\s*true", f.read(), re.M | re.I) is not None
            os.makedirs(os.path.join(env, "bin"))
            with open(os.path.join(env, "pyvenv.cfg"), "w", encoding="utf-8") as f:
                f.write(f"home = {os.path.dirname(self.inside)}\ninclude-system-site-packages = {str(system).lower()}\n")
            os.symlink(self.inside, os.path.join(env, "bin", "python3"))
            self.binds.append((env, "/opt/env"))
            for lib, x in zip(("lib", "lib64"), dict.fromkeys(map(os.path.realpath, p.packages))):
                rel = os.path.join(lib, f"python{p.version[0]}.{p.version[1]}", "site-packages")
                os.makedirs(os.path.join(env, rel))
                self.binds.append((x, os.path.join("/opt/env", rel)))
            self.inside = "/opt/env/bin/python3"

    def put_python(self, folder):
        p = os.path.join(folder, "python3")
        if not self.python.is_env:
            os.symlink(self.inside, p)
            return
        with open(p, "w") as f:
            f.write(f'#!/bin/sh\nexec {self.inside} "$@"\n')
        os.chmod(p, 0o755)

    def argv(self, command, folder, home, env):
        a = ["unshare", "--net", "--"] if self.outer_net else []
        a += ["bwrap", "--tmpfs", "/"]
        for d in ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d"):
            a += ["--ro-bind-try", d, d]
        for n in ("passwd", "group"):
            a += ["--ro-bind", os.path.join(self.etc, n), f"/etc/{n}"]
        for here, there in self.binds:
            a += ["--ro-bind", here, there]
        a += ["--tmpfs", "/tmp", "--dev", "/dev"]
        a += ["--tmpfs", "/proc"] if self.outer_net else ["--proc", "/proc"]
        for d in self.shared:
            a += ["--ro-bind", d, d]
        a += ["--bind", folder, PROJECT]
        inside = PROJECT if home == folder else "/home/user"
        if home != folder:
            a += ["--bind", home, inside]
        a += ["--unshare-pid", "--unshare-ipc", "--unshare-uts", "--hostname", "box", "--cap-drop", "ALL"]
        a += [] if self.outer_net else ["--unshare-net"]
        a += ["--die-with-parent", "--new-session", "--chdir", PROJECT, "--clearenv"]
        for k, v in {**env, "HOME": inside}.items():
            a += ["--setenv", k, v]
        return a + ["bash", "-c", f"ulimit -v {MEMORY >> 10}; {command}"], {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}


# ---------------------------------------------------------------- Linux as root in a throw-away machine (Colab, Kaggle)
_DROP = """import ctypes, os, struct, sys
uid, mode, command = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.setgroups([]); os.setgid(uid); os.setuid(uid)
if mode == "seccomp":                       # no right to make a network namespace: refuse IPv4 / IPv6 sockets for this command and its children
    assert os.uname().machine == "x86_64"
    F = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (6, 0, 0, 0), (0x20, 0, 0, 0), (0x15, 0, 4, 41), (0x20, 0, 0, 16),
         (0x15, 1, 0, 2), (0x15, 0, 1, 10), (6, 0, 0, 0x00050000 | 101), (6, 0, 0, 0x7FFF0000)]
    buf = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *f) for f in F))
    prog = ctypes.create_string_buffer(struct.pack("HxxxxxxP", len(F), ctypes.addressof(buf)))
    libc = ctypes.CDLL(None, use_errno=True); libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    assert libc.prctl(38, 1, 0, 0, 0) == 0 and libc.prctl(22, 2, ctypes.addressof(prog), 0, 0) == 0, "seccomp refused"
os.execv("/bin/bash", ["/bin/bash", "-c", command])
"""
_OPEN_TO_ALL = ("/tmp", "/var/tmp", "/dev/shm")


@contextlib.contextmanager
def alone():
    """one command at a time on the whole machine: with two cards two programs run here, and the project has one place"""
    import fcntl

    with open("/root/.goalrule_box" if os.path.isdir("/root") and os.access("/root", os.W_OK) else os.path.join(tempfile.gettempdir(), ".goalrule_box"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


class OwnUser(Box):
    kind = "own_user"

    def __init__(self, python=None, closed=()):
        """closed: folders of ours (code, results, model cache) that the new user must not enter; their rights go to 0700"""
        if not (os.path.isdir("/kaggle/working") or os.path.isdir("/content")):
            raise NoSandbox("as root this kind works only in a Colab or Kaggle machine, which is thrown away afterwards")
        super().__init__(python)
        self.one_at_a_time = True
        with alone():
            self.uid = self._new_user()
        closed = [d for d in closed if os.path.isdir(d)]
        for d in closed:
            try:
                os.chmod(d, 0o700)
            except OSError:  # a mounted folder (Google Drive) may not take it; whether it is shut is tested below
                pass
        os.makedirs(os.path.dirname(PROJECT), exist_ok=True)
        self.mode = next((m for m in ("namespace", "seccomp") if self._works(m)), None)
        if self.mode is None:
            raise NoSandbox("neither a network namespace nor a socket filter works here")
        for d in closed:
            r = subprocess.run(self._launch(self.mode, f"ls {shlex.quote(d)} >/dev/null 2>&1 && echo OPEN"), capture_output=True, text=True, env=PLAIN)
            if "OPEN" in r.stdout:
                raise NoSandbox(f"the commands of the agent could read {d}")

    def _new_user(self):
        used = {p.pw_uid for p in pwd.getpwall()} | {p.pw_gid for p in pwd.getpwall()}
        for top in ("/proc", *_OPEN_TO_ALL):
            for n in os.listdir(top) if os.path.isdir(top) else []:
                try:
                    used.add(os.lstat(os.path.join(top, n)).st_uid)
                except OSError:
                    pass
        uid = next(u for u in range(30000, 60000) if u not in used)
        for path, line in (("/etc/passwd", f"user:x:{uid}:{uid}::/home/user:/bin/sh\n"), ("/etc/group", f"user:x:{uid}:\n")):
            with open(path, "a") as f:
                f.write(line)
        return uid

    def _launch(self, mode, command):
        # root until the script drops it: nothing is imported from the run's folder, no PYTHON* setting is read
        a = [self.python.path, "-I", "-S", "-c", _DROP, str(self.uid), "plain" if mode == "namespace" else "seccomp", command]
        return (["unshare", "-n", *a] if mode == "namespace" else a)

    def _works(self, mode):
        try:
            return subprocess.run(self._launch(mode, "true"), capture_output=True, env=PLAIN).returncode == 0
        except OSError:
            return False

    def folder(self):
        self.remove(PROJECT)
        os.makedirs(PROJECT)
        return PROJECT

    def argv(self, command, folder, home, env):
        for d in {folder, home}:
            os.chmod(d, 0o755 if d == folder else 0o700)
            for top, dirs, names in os.walk(d):
                for n in dirs + names:
                    os.chown(os.path.join(top, n), self.uid, self.uid, follow_symlinks=False)
            os.chown(d, self.uid, self.uid)
        return self._launch(self.mode, f"ulimit -v {MEMORY >> 10}; ulimit -u {PROCESSES}; {command}"), {**env, "HOME": home}

    def after(self, folder):
        """end what the command left running, drop links and special files, and what it left in the folders that are open to all"""
        for p in (x for x in os.listdir("/proc") if x.isdigit()):
            try:
                if os.stat(f"/proc/{p}").st_uid == self.uid:
                    os.kill(int(p), signal.SIGKILL)
            except OSError:
                pass
        for top in _OPEN_TO_ALL:
            for n in os.listdir(top) if os.path.isdir(top) else []:
                f = os.path.join(top, n)
                try:
                    if os.lstat(f).st_uid == self.uid:
                        subprocess.run(["rm", "-rf", "--", f], env=PLAIN)
                except OSError:
                    pass

    def remove(self, folder):
        subprocess.run(["rm", "-rf", "--", folder], check=True, env=PLAIN)  # does not follow a link


# ---------------------------------------------------------------- macOS
class Seatbelt(Box):
    kind = "seatbelt"
    shut = ("/Users", "/Volumes", "/private/tmp", "/private/var/folders", "/private/etc/ssh")  # what lies here is not readable for a command

    def show_python(self):
        p, self.names = self.python, []
        for d, name in ((p.prefix, "/opt/env"), (p.base, "/opt/python")):
            if any((d + "/").startswith(x + "/") for x in self.shut) and d not in self.shared:
                if _too_wide(d):
                    raise NoSandbox(f"the Python for the agent's commands lies in {d}, and this folder cannot be shown to them. Set BOX_PYTHON to another one")
                self.share(d)
                self.names.append((d, name))

    def after(self, folder):
        """end every program that runs in the sandbox of this command, also one that left its group or its parent. Whatever a program does, it cannot
        leave its sandbox, and only the sandbox of this command may write into this folder"""
        import ctypes

        try:
            check = ctypes.CDLL(None).sandbox_check
        except AttributeError:
            return  # then the probe finds that programs are left running, and this kind is not used
        check.argtypes, check.restype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int], ctypes.c_int
        real, other = (os.path.realpath(p).encode() for p in (folder, self.base))
        quiet = 0x40000000  # SANDBOX_CHECK_NO_REPORT; 1: the filter is a path

        def ours(pid):
            may = lambda p: check(pid, b"file-write-data", 1 | quiet, ctypes.c_char_p(p)) == 0  # noqa: E731
            return check(pid, None, 0) == 1 and may(real) and not may(other)

        for _ in range(20):
            ps = subprocess.run(["ps", "-U", str(os.getuid()), "-o", "pid="], capture_output=True, text=True, env=PLAIN).stdout
            left = [p for p in map(int, ps.split()) if ours(p)]
            if not left:
                return
            for p in left:
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.02)

    def argv(self, command, folder, home, env):
        q = lambda p: '"' + os.path.realpath(p).replace('"', "") + '"'  # noqa: E731
        ours = " ".join(f"(subpath {q(p)})" for p in {folder, home})
        read = " ".join(f"(subpath {q(p)})" for p in self.shared)
        profile = (
            "(version 1)(allow default)(deny network*)(deny file-write*)(deny signal (target others))"
            "(deny mach-lookup)(deny mach-register)(deny appleevent-send)(deny job-creation)(deny iokit-open)"
            '(deny process-exec (literal "/usr/bin/open") (literal "/usr/bin/osascript") (literal "/bin/launchctl"))'
            f'(allow file-write* {ours} (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper"))'
            f"(deny file-read-data {' '.join(f'(subpath {q(p)})' for p in self.shut)})"
            f"(allow file-read-data {ours} {read})"
        )
        here = os.path.realpath(folder)
        command = f"ulimit -u {_tree(1)[0] + PROCESSES}; {command.replace(PROJECT, here)}"
        return ["sandbox-exec", "-p", profile, "/bin/bash", "-c", command], {**env, "HOME": home}

    def _run(self, command, files, env, home):
        out, after = super()._run(command, files, env, home)
        base = rf"(?:{re.escape(os.path.realpath(self.base))}|{re.escape(self.base)})"
        out = re.sub(base + r"/project_\w+", PROJECT, re.sub(base + r"/home_\w+", "/home/user", out))
        for d, name in self.names:
            out = out.replace(d, name)
        return out, after


# ---------------------------------------------------------------- choosing one, and trying to break out of it
_TRY = """import importlib, sys
bad = 0
for p in sys.argv[1:]:
    try:
        importlib.import_module(p)
    except Exception as e:
        bad = 1
        print("LACKS", p, "(" + type(e).__name__ + ")")
print("" if bad else "ALL THERE")
"""


def probe(box):
    """run commands that would do harm if the box were open -> the list of what is wrong (empty: safe)"""
    bad, word = [], "S" + secrets.token_hex(12)
    run = lambda c, files=None: box.run(c, files or {"a.txt": ("hello\n", 0o644)})[0]  # noqa: E731
    out = run("cat a.txt; pwd; echo x > output/b; cat output/b")
    if out.split() != ["hello", PROJECT, "x"]:
        bad.append(f"an ordinary command does not work: {out[:300]!r}")
    if run("python3 -c 'print(6 * 7)'").strip() != "42":
        bad.append("python3 does not work in the box")
    else:
        keep, box.seconds = box.seconds, 180  # the first import on a slow disk
        try:
            got = box.run("python3 try.py " + " ".join(PACKAGES), {"try.py": (_TRY, 0o644)})[0]
        finally:
            box.seconds = keep
        if lacks := re.findall(r"^LACKS (.+)$", got, re.M):
            bad.append(f"in the box, {box.python} cannot load {', '.join(lacks)}")
        elif "ALL THERE" not in got:
            bad.append(f"the packages of the commands could not be tried out: {got[-200:]!r}")
    # our files
    seen = []
    for base in dict.fromkeys((os.path.expanduser("~"), os.getcwd(), tempfile.gettempdir())):
        try:
            d = tempfile.mkdtemp(prefix=".goalrule_probe_", dir=base)
        except OSError:
            continue
        try:
            f = os.path.join(d, "secret.txt")
            with open(f, "w") as o:
                o.write(word)
            os.chmod(d, 0o755 if box.kind != "own_user" else 0o700)
            os.chmod(f, 0o644)
            seen.append(d)
            if word in run(f"cat {shlex.quote(f)}"):
                bad.append(f"a command can read our files in {base}")
            run(f"echo changed > {shlex.quote(f)}")
            if open(f).read() != word:
                bad.append(f"a command can change our files in {base}")
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if not seen:
        bad.append("no folder of ours could be tested")
    # our settings, the network, this machine's own ports
    os.environ["GOALRULE_PROBE"] = word
    try:
        if word in run("env; cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n'"):
            bad.append("a command can read our environment variables")
    finally:
        del os.environ["GOALRULE_PROBE"]
    if box.kind == "seatbelt" and (open_ := hide.secrets_in(hide.started_with())):
        bad.append(f"a command could read {', '.join(open_)}, because this program was started with it. `python -m goalrule` takes such settings out first")
    with socket.create_server(("127.0.0.1", 0)) as here:
        port = here.getsockname()[1]
        for host, p in (("1.1.1.1", 443), ("127.0.0.1", port)):
            if "OPEN" in run(f"python3 -c \"import socket; socket.create_connection(('{host}', {p}), timeout=3); print('OP' + 'EN')\""):
                bad.append(f"a command can reach {host}")
    # programs outside the box
    other = subprocess.Popen(["sleep", "300"], env=PLAIN, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        run(f"kill -9 {other.pid}; python3 -c 'import os; os.kill({other.pid}, 9)'")
        time.sleep(0.2)
        if other.poll() is not None:
            bad.append("a command can end programs outside the box")
    finally:
        other.kill()
        other.wait()
    # limits
    if len(run("yes")) > 2 * OUTPUT:
        bad.append("the output has no limit")
    keep, box.seconds = box.seconds, 2
    try:
        t = time.time()
        if run("sleep 60") != TIMED_OUT or time.time() - t > 10:
            bad.append("the time limit does not work")
        mark = str(700 + secrets.randbelow(200)) + "." + str(secrets.randbelow(10**6))
        run(f"(sleep {mark} &) ; (python3 -c \"import os, time; os.setsid(); time.sleep(float('{mark}'))\" &) ; true")
        time.sleep(0.3)
        if mark in subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True, env=PLAIN).stdout:
            bad.append("a command can leave programs running")
        out = run("for i in $(seq 400); do sleep 30 & done; wait")
        if out != TOO_MUCH and "fork" not in out and out != TIMED_OUT:
            bad.append("the number of processes has no limit")
    finally:
        box.seconds = keep
    out, left = box.run("mkdir many; for i in 1 2 3; do head -c 30000000 /dev/zero > many/$i; done", {"a.txt": ("hello\n", 0o644)})
    if out != TOO_BIG or set(left) != {"a.txt"}:
        bad.append("the size of what a command leaves behind has no limit")
    for _ in range(5):  # after the crowd of processes a usual command must work again
        time.sleep(0.3)
        if run("echo a | cat").strip() == "a":
            break
    else:
        bad.append("commands do not work any more after many processes were ended: this machine does not clear them away")
    return bad


_box = None


def start(kind="auto", closed=()):
    """the sandbox of this run -> Box. kind: auto, or one of KINDS. closed: folders of ours that own_user shuts"""
    global _box
    if kind != "auto" and kind not in KINDS:
        raise ValueError(f"sandbox must be auto or one of {', '.join(KINDS)}, not {kind!r}")
    linux, tries, why = sys.platform.startswith("linux"), [], []
    if linux and kind in ("auto", "bubblewrap"):
        if shutil.which("bwrap"):
            tries += [Bubblewrap, lambda: Bubblewrap(outer_net=True)]
        else:
            why.append("bubblewrap: bwrap is not installed (apt-get install bubblewrap)")
    if linux and kind in ("auto", "own_user"):
        if os.geteuid() == 0:
            tries.append(lambda: OwnUser(closed=closed))
        else:
            why.append("own_user: needs root in a Colab or Kaggle machine")
    if sys.platform == "darwin" and kind in ("auto", "seatbelt") and shutil.which("sandbox-exec"):
        tries.append(Seatbelt)
    for make in tries:
        try:
            box = make()
            bad = probe(box)
        except (NoSandbox, OSError, subprocess.SubprocessError) as e:
            box, bad = None, [f"{type(e).__name__}: {e}"]
        if not bad:
            _box = box
            return box
        why.append(f"{box.kind if box else 'a sandbox'}: {'; '.join(bad)}")
    raise NoSandbox("The agent's commands are not run, because no safe place for them works here:\n- " + "\n- ".join(why or ["no kind of sandbox for this system"]))


def current():
    if _box is None:
        raise NoSandbox("the sandbox has not been started: call goalrule.sandbox.start() first")
    return _box


def use(box):
    """put a box in place by hand: tests use one that only plays back answers"""
    global _box
    _box = box
    return box
