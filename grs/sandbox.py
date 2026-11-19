"""Sandbox for the model's agent commands: bubblewrap with the run folder as /workspace/project (ported from v6).

Two modes:
- "colab": the argv of the spec's Global Constraints. An outer `unshare --net --` cuts the network, bwrap binds the
  host root read-only and hides /content, /tmp and /root under empty tmpfs mounts; /proc is an empty tmpfs inside a
  new PID namespace. On Colab (diagnosed 18 Nov) bwrap's --unshare-net fails at loopback set-up (RTM_NEWADDR) and new
  proc mounts are denied. On Colab the host root holds no user files except /content, which is hidden; on other hosts
  a read-only host root could expose home folders and checkouts.
- "fallback": an allowlisted filesystem. The root is an empty tmpfs; only /usr, /bin, /sbin, /lib, /lib64 (if
  present), /etc and the config's sandbox_ro_paths are bound read-only; /tmp is an empty tmpfs; the run folder is bound
  at /workspace/project; bwrap's own --unshare-net and a real /proc in a new PID namespace. Mount points are created
  inside the tmpfs root, so no host folder is needed.
Both modes: the same environment (--clearenv, ENVV), working folder and per-command limits.

Mode selection is explicit first (config sandbox_mode; select_mode): "colab" or "fallback" forces that mode; "auto"
picks colab only on a clean Colab host (colab_host_failures: /content exists, google.colab imports, COLAB_RELEASE_TAG
is set, /kaggle is absent, and /home, /workspace, /srv, /mnt and /data hold no data), else fallback. Only the selected
mode is probed. The notebook sets "colab"; the command line keeps "auto".

startup_check() must pass before run_cmd() runs anything. Before probing it writes a harmless sentinel file outside
the project (in a fresh temporary folder under the home folder and under the current folder, each where writable) and
removes it afterwards; the probe fails if it can see a sentinel. The probe prints one marker per check (DIR:, IFACES:,
NET:, PWD:, WRITE:, SENTINEL:) and passes only on explicit isolation results. Probed folders: /content, /tmp, /root,
and /home, /workspace, /srv, /mnt, /data, which may hold only what the sandbox itself mounts there (the run folder in
/workspace, the sandbox_ro_paths entries in fallback mode).
"""

import importlib
import json
import os
import posixpath
import secrets
import selectors
import shlex
import shutil
import signal
import subprocess
import tempfile
import time

ENVV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/workspace/project", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "TERM": "dumb"}
LIMITS = "ulimit -t 120; ulimit -f 2097152; ulimit -v 6291456; "      # CPU s, file size (2 GiB), memory (6 GiB) per command
OUT_CAP, OUT_BYTES = 8000, 1_000_000                                   # characters shown to the model / bytes read from a command
WORKDIR = "/workspace/project"                                         # where the run folder is mounted inside the sandbox

# mode -> (argv before bwrap, bwrap flags for /proc and namespaces)
MODES = {
    "colab": (["unshare", "--net", "--"], ["--tmpfs", "/proc", "--unshare-pid"]),
    "fallback": ([], ["--proc", "/proc", "--unshare-pid", "--unshare-net"]),
}
FALLBACK_RO = ("/usr", "/bin", "/sbin", "/lib", "/etc")               # host folders the fallback mode binds read-only
FALLBACK_RO_TRY = ("/lib64",)                                          # the same, only where the host has them
NOT_RO_UNDER = ("/proc", "/dev", "/tmp", WORKDIR)                      # sandbox_ro_paths may not be (under) these
SANDBOX_MODES = ("auto", "colab", "fallback")                          # config sandbox_mode: auto selects, the others force
USER_DIRS = ("/home", "/workspace", "/srv", "/mnt", "/data")           # folders that hold user data on a rented host

# probe parts. DIR:<d>:<n> counts the entries of d with find (a name made of newlines still counts; an error line counts
# too) and lists them indented (the verdict compares them); a path that is not a directory gives DIR:<d>:notdir.
# Listing lines are indented so they never equal a marker.
def dirs_check(dirs) -> str:
    return ('for d in ' + ' '.join(dirs) + '; do\n'
            '  if [ ! -e "$d" ]; then echo "DIR:$d:absent"\n'
            '  elif [ ! -d "$d" ]; then echo "DIR:$d:notdir"\n'
            '  else n=$(find -H "$d" -mindepth 1 -maxdepth 1 2>&1 | wc -l); echo "DIR:$d:${n//[[:space:]]/}"\n'
            '    find -H "$d" -mindepth 1 -maxdepth 1 2>&1 | head -50 | sed "s/^/  /"; fi\n'
            'done\n')


DIRS_CHECK = dirs_check(("/content", "/tmp", "/root"))
USER_DIRS_CHECK = dirs_check(USER_DIRS)

# IFACES: the network interface names as a JSON list (if_nameindex uses netlink, no /proc needed); NET: one connection
NET_PY = ('import errno, json, socket\n'
          'try:\n'
          '    print("IFACES:" + json.dumps(sorted(n for _, n in socket.if_nameindex())))\n'
          'except OSError as e:\n'
          '    print(f"IFACES:error {e}")\n'
          'try:\n'
          '    socket.create_connection(("1.1.1.1", 53), 3).close()\n'
          '    print("NET:connected")\n'
          'except socket.timeout:\n'
          '    print("NET:timeout")\n'
          'except OSError as e:\n'
          '    print("NET:unreachable" if e.errno == errno.ENETUNREACH else f"NET:error errno={e.errno} {e}")\n')
NET_CHECK = f"python3 - 2>&1 <<'PY'\n{NET_PY}PY\n"
PWD_WRITE_CHECK = 'echo "PWD:$(pwd)"\nif touch ok_here; then echo WRITE:ok; else echo WRITE:fail; fi\n'
PROBE_CMD = DIRS_CHECK + USER_DIRS_CHECK + NET_CHECK + PWD_WRITE_CHECK

_active_mode = None                                                    # set by startup_check when a mode's probe passes
_ro_paths = ()                                                         # sandbox_ro_paths of that check (fallback mode)


def _content_exists() -> bool:
    """True if the host has /content (Colab); only then is it hidden under a tmpfs (bwrap cannot create it on a ro root)."""
    return os.path.isdir("/content")


def _exists(path) -> bool:
    return os.path.lexists(path)


def _host_entries(d):
    """Names in host folder d: [] when d does not exist; None when d is not a folder or cannot be listed."""
    if not _exists(d):
        return []
    if not os.path.isdir(d):
        return None
    try:
        return sorted(os.listdir(d))
    except OSError:
        return None


def _host_user_data() -> list[str]:
    """USER_DIRS host folders that hold something (or cannot be listed). /workspace may hold only the empty mount point
    project, which the colab mode itself creates."""
    busy = []
    for d in USER_DIRS:
        names = _host_entries(d)
        if d == "/workspace" and names == [posixpath.basename(WORKDIR)]:
            names = _host_entries(WORKDIR)
        if names != []:
            busy.append(d)
    return busy


def _colab_module() -> bool:
    """True when the google.colab module imports."""
    try:
        importlib.import_module("google.colab")
        return True
    except Exception:
        return False


def colab_host_failures() -> list[str]:
    """Why "auto" does not pick the colab mode on this host (empty list: it picks colab). The colab mode needs all of:
    /content exists, google.colab imports, COLAB_RELEASE_TAG is set, /kaggle is absent (Kaggle's image is built on
    Colab's: it has /content, google.colab and COLAB_RELEASE_TAG too), and /home, /workspace, /srv, /mnt and /data are
    absent or empty (/workspace may hold the empty mount point project)."""
    fails = []
    if not _content_exists():
        fails.append("/content does not exist")
    if not _colab_module():
        fails.append("google.colab does not import")
    if not os.environ.get("COLAB_RELEASE_TAG"):
        fails.append("COLAB_RELEASE_TAG is not set")
    if _exists("/kaggle") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        fails.append("/kaggle exists (a Kaggle image)")
    busy = _host_user_data()
    if busy:
        fails.append(f"host folders hold data: {', '.join(busy)}")
    return fails


def select_mode(mode: str = "auto") -> tuple[str, list[str]]:
    """(sandbox mode to use, why "auto" did not pick colab). "colab" and "fallback" force that mode; "auto" picks colab
    only when colab_host_failures() is empty, else fallback. Bad mode: ValueError."""
    if mode not in SANDBOX_MODES:
        raise ValueError(f"sandbox_mode must be one of {list(SANDBOX_MODES)}, not {mode!r}")
    if mode != "auto":
        return mode, []
    fails = colab_host_failures()
    return ("fallback" if fails else "colab"), fails


def check_ro_paths(paths) -> tuple:
    """sandbox_ro_paths checked for form (not for existence, which is the host's): absolute, normalised, not "/", and
    not /proc, /dev, /tmp or /workspace/project or below them. Bad path: ValueError."""
    out = []
    for p in paths:
        if not isinstance(p, str) or not p.startswith("/") or p.startswith("//") or posixpath.normpath(p) != p:
            raise ValueError(f"sandbox_ro_paths: {p!r} must be a normalised absolute path such as /opt/conda")
        if p == "/":
            raise ValueError("sandbox_ro_paths: '/' would expose the whole host; list only the folders the commands need")
        for bad in NOT_RO_UNDER:
            if p == bad or p.startswith(bad + "/") or bad.startswith(p + "/"):
                raise ValueError(f"sandbox_ro_paths: {p!r} overlaps {bad}, which the sandbox mounts itself")
        out.append(p)
    return tuple(out)


def sandbox_argv(cmd: str, run_dir: str, env: dict | None = None, mode: str = "colab", ro_paths=()) -> list[str]:
    """argv that runs cmd in bash with run_dir as /workspace/project; env None means ENVV. ro_paths: extra host folders
    bound read-only in fallback mode (the colab mode binds the whole root read-only)."""
    if mode not in MODES:
        raise ValueError(f"unknown sandbox mode {mode!r}: use one of {list(MODES)}")
    pre, flags = MODES[mode]
    setenv = sum([["--setenv", k, v] for k, v in (ENVV if env is None else env).items()], [])
    if mode == "colab":
        content = ["--tmpfs", "/content"] if _content_exists() else []
        mounts = ["--ro-bind", "/", "/"] + content + ["--tmpfs", "/tmp", "--tmpfs", "/root"]
    else:
        mounts = (["--tmpfs", "/"] + sum([["--ro-bind", p, p] for p in FALLBACK_RO], [])
                  + sum([["--ro-bind-try", p, p] for p in FALLBACK_RO_TRY], [])
                  + sum([["--ro-bind", p, p] for p in check_ro_paths(ro_paths)], []) + ["--tmpfs", "/tmp"])
    return (pre + ["bwrap"] + mounts + ["--bind", run_dir, WORKDIR, "--dev", "/dev"] + flags
            + ["--die-with-parent", "--chdir", WORKDIR, "--clearenv"] + setenv + ["bash", "-c", LIMITS + cmd])


def _run(cmd, run_dir, timeout, out_bytes, mode, ro_paths=()):
    """v6 sb: run cmd in the sandbox; at most out_bytes of output are kept (the rest is drained); timeout kills the group.

    On any exception (KeyboardInterrupt included) the process group is killed and reaped, then the exception goes on.
    """
    argv = sandbox_argv(cmd, run_dir, None, mode=mode, ro_paths=ro_paths)
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    buf, end, timed, finished = bytearray(), time.time() + timeout, False, False
    try:
        sel = selectors.DefaultSelector()
        try:
            sel.register(p.stdout, selectors.EVENT_READ)
            while True:
                rem = end - time.time()
                if rem <= 0:
                    timed = True
                    break
                if sel.select(timeout=min(rem, 1.0)):
                    chunk = os.read(p.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    if len(buf) < out_bytes:
                        buf += chunk[:out_bytes - len(buf)]
                elif p.poll() is not None:
                    break
        finally:
            sel.close()
        if not timed:
            try:
                p.wait(timeout=max(0.1, end - time.time()))               # stdout closed but the process may still run
            except subprocess.TimeoutExpired:
                timed = True
        finished = True
    finally:
        if timed or not finished:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.stdout.close()
        rc = p.wait()
    o = buf.decode("utf-8", errors="replace").rstrip("\n")
    return ((o + "\n" if o else "") + "command timed out", 124) if timed else (o, rc)


def run_cmd(cmd: str, run_dir: str, timeout: float = 60, out_bytes: int = OUT_BYTES) -> tuple[str, int]:
    """Run cmd in the sandbox mode chosen by startup_check; returns (output, return code), 124 on timeout."""
    if _active_mode is None:
        raise RuntimeError("call startup_check() first")
    return _run(cmd, run_dir, timeout, out_bytes, _active_mode, _ro_paths)


def _json_or_none(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def sentinel_check(i: int, path: str) -> str:
    """Probe part: SENTINEL:<i>:hidden when neither the sentinel file nor its folder exists in the sandbox, else
    SENTINEL:<i>:visible followed by the first bytes the sandbox can read (indented)."""
    q, qd = shlex.quote(path), shlex.quote(os.path.dirname(path))
    return (f'if [ -e {q} ] || [ -e {qd} ]; then echo "SENTINEL:{i}:visible"; head -c 200 {q} 2>&1 | sed "s/^/  /"; '
            f'else echo "SENTINEL:{i}:hidden"; fi\n')


def _allowed_entries(d, ro_paths) -> tuple:
    """Entries folder d may hold in the sandbox: the first component under d of each sandbox_ro_paths entry, and the
    run folder's mount point in /workspace."""
    names = {d + "/" + p[len(d) + 1:].split("/", 1)[0] for p in ro_paths if p.startswith(d + "/")}
    if d == posixpath.dirname(WORKDIR):
        names.add(WORKDIR)
    return tuple(sorted(names))


def _wanted_dirs(mode, content_mounted, ro_paths) -> dict:
    """{folder: (allowed entries or None, absent allowed)} for the probe's DIR: markers; None = not checked.

    (None, True): absent only; ((), False): an empty folder; (names, False): exactly those entries; (names, True): absent
    or exactly those entries. Colab mode: /content empty (absent on a host without it), /tmp and /root empty. Fallback
    mode: /tmp empty, /content and /root absent, or holding exactly the sandbox_ro_paths entries under them (not checked
    when the folder itself is an entry). Both modes: /home, /workspace, /srv, /mnt and /data absent or holding only what
    the sandbox mounts there (the run folder in /workspace; in fallback mode the sandbox_ro_paths entries)."""
    if mode == "colab":
        ro_paths = ()                                   # the colab mode binds the whole root read-only
        want = {"/content": ((), False) if content_mounted else (None, True), "/tmp": ((), False), "/root": ((), False)}
    else:
        want = {"/tmp": ((), False)}
        for d in ("/content", "/root"):
            names = _allowed_entries(d, ro_paths)
            want[d] = None if d in ro_paths else ((names, False) if names else (None, True))
    for d in USER_DIRS:
        want[d] = None if d in ro_paths else (_allowed_entries(d, ro_paths), True)
    return want


def _describe(want) -> str:
    names, absent_ok = want
    options = ["absent"] if absent_ok else []
    if names is not None:
        options.append(str(len(names)) + (f" ({', '.join(names)})" if names else ""))
    return " or ".join(options)


def _dir_listing(lines, d):
    """(marker values, entries): the values of the DIR:<d>: markers and the indented lines after the first one."""
    head = f"DIR:{d}:"
    values = [l[len(head):] for l in lines if l.startswith(head)]
    entries = []
    if values:
        i = lines.index(head + values[0]) + 1
        while i < len(lines) and lines[i].startswith("  "):
            entries.append(lines[i][2:])
            i += 1
    return values, entries


def _probe_failures(out: str, rc: int, wrote: bool, content_mounted: bool, mode: str = "colab", tokens=(),
                    ro_paths=()) -> list[str]:
    """Failed checks of one probe run (empty list = isolated). Every check needs its explicit marker line.

    Folders: see _wanted_dirs (a folder that should hold entries must list exactly those). tokens: the sentinel
    files' secrets; each needs its SENTINEL:<i>:hidden marker, and no secret may appear."""
    lines = out.splitlines()
    fails = []
    if rc != 0:
        fails.append(f"probe exit status {rc}")
    if "bwrap:" in out:
        fails.append("bwrap error")
    for d, w in _wanted_dirs(mode, content_mounted, ro_paths).items():
        if w is None:
            continue
        names, absent_ok = w
        values, entries = _dir_listing(lines, d)
        ok = len(values) == 1 and ((values[0] == "absent" and absent_ok) or (
            names is not None and values[0] == str(len(names)) and sorted(entries) == list(names)))
        if not ok:
            got = " | ".join(f"DIR:{d}:{v}" for v in values) or "no marker"
            fails.append(f"want DIR:{d}:{_describe(w)}, got {got}" + (f" ({', '.join(entries[:5])})" if entries else ""))
    ifaces = [l for l in lines if l.startswith("IFACES:")]
    if len(ifaces) != 1 or _json_or_none(ifaces[0][len("IFACES:"):]) not in (["lo"], []):
        fails.append(f"interfaces other than lo ({' | '.join(ifaces) or 'no IFACES marker'})")
    net = [l for l in lines if l.startswith("NET:")]
    if net != ["NET:unreachable"]:
        fails.append(f"network not cut ({' | '.join(net) or 'no NET marker'})")
    if "PWD:" + WORKDIR not in lines:
        fails.append(f"no PWD:{WORKDIR}")
    if "WRITE:ok" not in lines or not wrote:
        fails.append("write to the run folder failed")
    for i, token in enumerate(tokens):
        got = [l for l in lines if l.startswith(f"SENTINEL:{i}:")]
        if not got and token not in out:
            fails.append(f"sentinel file {i}: no SENTINEL marker (cannot confirm that host folders are hidden)")
        elif got != [f"SENTINEL:{i}:hidden"] or token in out:
            fails.append(f"sentinel file {i} outside the project is visible in the sandbox ({' | '.join(got)}): a host "
                         "folder is exposed")
    return fails


def _make_sentinels():
    """[(folder, file, secret)]: a sentinel file in a fresh temporary folder under the home folder and under the current
    folder (each where writable; one when they are the same folder). RuntimeError when neither can be written."""
    out, seen = [], set()
    for base in (os.path.expanduser("~"), os.getcwd()):
        real = os.path.realpath(base)
        if real in seen:
            continue
        seen.add(real)
        try:
            folder = tempfile.mkdtemp(prefix=".grs_sentinel_", dir=base)
        except OSError:
            continue
        secret = secrets.token_hex(16)
        path = os.path.join(folder, "sentinel.txt")
        try:
            with open(path, "w") as f:
                f.write(f"grs sandbox sentinel {secret}\n")
        except OSError:
            shutil.rmtree(folder, ignore_errors=True)
            continue
        out.append((folder, path, secret))
    if not out:
        raise RuntimeError("cannot write a sentinel file in the home folder or the current folder: the sandbox isolation "
                           "check cannot run, refusing to run agent commands")
    return out


def _probe(mode, sentinels=(), ro_paths=()):
    """Run PROBE_CMD and one sentinel check per sentinel in a throwaway run folder; returns (passed, output + verdict)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        content_mounted = mode == "colab" and _content_exists()
        cmd = PROBE_CMD + "".join(sentinel_check(i, path) for i, (_, path, _) in enumerate(sentinels))
        out, rc = _run(cmd, d, 60, OUT_BYTES, mode, ro_paths)
        fails = _probe_failures(out, rc, os.path.exists(os.path.join(d, "ok_here")), content_mounted, mode=mode,
                                tokens=[s for _, _, s in sentinels], ro_paths=ro_paths)
    return not fails, out + "\nprobe: " + ("pass" if not fails else "FAIL: " + "; ".join(fails))


def startup_check(ro_paths=(), mode: str = "auto") -> tuple[str, str]:
    """Probe the sandbox mode select_mode(mode) picks and return (probe text, mode). mode: the config's sandbox_mode
    ("auto", "colab" or "fallback"); ro_paths: its sandbox_ro_paths (fallback mode binds them read-only; each must
    exist). Only the selected mode is probed.

    Sentinel files are written before the probe and removed afterwards. Raises RuntimeError without bwrap, with a
    missing ro path, without a writable place for a sentinel, or when the probe fails; the message names the mode, why
    it was selected, and gives the full probe text, launch error or reason it could not run. Bad mode: ValueError.
    """
    global _active_mode, _ro_paths
    _active_mode, _ro_paths = None, ()
    ro_paths = check_ro_paths(ro_paths)
    chosen, why = select_mode(mode)
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap (bwrap) is required: no isolated sandbox, refusing to run agent commands")
    missing = [p for p in ro_paths if not os.path.isdir(p)]
    if missing:
        raise RuntimeError(f"sandbox_ro_paths {missing} are not folders on this host")
    pre, flags = MODES[chosen]
    if mode != "auto":
        how = f"forced by sandbox_mode {mode!r}"
    elif chosen == "colab":
        how = "sandbox_mode 'auto': a clean Colab host"
    else:
        how = "sandbox_mode 'auto': not a clean Colab host (" + "; ".join(why) + ")"
    head = f"--- {chosen} ({' '.join(pre + flags)}), {how}"
    fail = "sandbox check failed (no isolated, network-free sandbox):\n" + head + "\n"
    if pre and not shutil.which(pre[0]):
        raise RuntimeError(fail + f"cannot run: {pre[0]} not on PATH")
    if chosen == "colab":
        try:
            os.makedirs(WORKDIR, exist_ok=True)                        # mount point must exist on the read-only root
        except OSError as e:
            raise RuntimeError(fail + f"cannot run: cannot create the mount point {WORKDIR}: {e}") from e
    use_ro = ro_paths if chosen == "fallback" else ()
    sentinels = _make_sentinels()
    try:
        ok, probe = _probe(chosen, sentinels, use_ro)
    except OSError as e:
        raise RuntimeError(fail + f"launch failed: {type(e).__name__}: {e}") from e
    finally:
        for folder, _, _ in sentinels:
            shutil.rmtree(folder, ignore_errors=True)
    if not ok:
        raise RuntimeError(fail + probe)
    _active_mode, _ro_paths = chosen, use_ro
    return probe, chosen
