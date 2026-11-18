"""Sandbox for the model's agent commands: bubblewrap with the run folder as /workspace/project (ported from v6).

Two modes cut the network:
- "colab": an outer `unshare --net --`, and /proc is an empty tmpfs inside a new PID namespace. On Colab (diagnosed
  18 Nov) bwrap's --unshare-net fails at loopback set-up (RTM_NEWADDR) and new proc mounts are denied.
- "fallback": bwrap's own --unshare-net and a real /proc, for hosts without a working outer unshare (a rented GPU box).

startup_check() must pass before run_cmd() runs anything; it picks the first mode whose probe passes. The probe
prints one marker per check (DIR:, IFACES:, NET:, PWD:, WRITE:) and passes only on explicit isolation results.
"""

import json
import os
import selectors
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

# mode -> (argv before bwrap, bwrap flags for /proc and namespaces); startup_check tries them in this order
MODES = {
    "colab": (["unshare", "--net", "--"], ["--tmpfs", "/proc", "--unshare-pid"]),
    "fallback": ([], ["--proc", "/proc", "--unshare-pid", "--unshare-net"]),
}

# probe parts. DIR:<d>:<n> counts the entries of d with find (a name made of newlines still counts; an error line counts
# too); a path that is not a directory gives DIR:<d>:notdir. Listing lines are indented so they never equal a marker.
DIRS_CHECK = ('for d in /content /tmp /root; do\n'
              '  if [ ! -e "$d" ]; then echo "DIR:$d:absent"\n'
              '  elif [ ! -d "$d" ]; then echo "DIR:$d:notdir"\n'
              '  else n=$(find -H "$d" -mindepth 1 -maxdepth 1 2>&1 | wc -l); echo "DIR:$d:${n//[[:space:]]/}"\n'
              '    find -H "$d" -mindepth 1 -maxdepth 1 2>&1 | head -50 | sed "s/^/  /"; fi\n'
              'done\n')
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
PROBE_CMD = DIRS_CHECK + NET_CHECK + PWD_WRITE_CHECK

_active_mode = None                                                    # set by startup_check when a mode's probe passes


def _content_exists() -> bool:
    """True if the host has /content (Colab); only then is it hidden under a tmpfs (bwrap cannot create it on a ro root)."""
    return os.path.isdir("/content")


def sandbox_argv(cmd: str, run_dir: str, env: dict | None = None, mode: str = "colab") -> list[str]:
    """argv that runs cmd in bash with run_dir as /workspace/project; env None means ENVV."""
    if mode not in MODES:
        raise ValueError(f"unknown sandbox mode {mode!r}: use one of {list(MODES)}")
    pre, flags = MODES[mode]
    content = ["--tmpfs", "/content"] if _content_exists() else []
    setenv = sum([["--setenv", k, v] for k, v in (ENVV if env is None else env).items()], [])
    return (pre + ["bwrap", "--ro-bind", "/", "/"] + content + ["--tmpfs", "/tmp", "--tmpfs", "/root",
                                                             "--bind", run_dir, WORKDIR, "--dev", "/dev"] + flags
            + ["--die-with-parent", "--chdir", WORKDIR, "--clearenv"] + setenv + ["bash", "-c", LIMITS + cmd])


def _run(cmd, run_dir, timeout, out_bytes, mode):
    """v6 sb: run cmd in the sandbox; at most out_bytes of output are kept (the rest is drained); timeout kills the group.

    On any exception (KeyboardInterrupt included) the process group is killed and reaped, then the exception goes on.
    """
    argv = sandbox_argv(cmd, run_dir, None, mode=mode)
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
    return _run(cmd, run_dir, timeout, out_bytes, _active_mode)


def _json_or_none(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def _probe_failures(out: str, rc: int, wrote: bool, content_mounted: bool) -> list[str]:
    """Failed checks of one probe run (empty list = isolated). Every check needs its explicit marker line."""
    lines = out.splitlines()
    fails = []
    if rc != 0:
        fails.append(f"probe exit status {rc}")
    if "bwrap:" in out:
        fails.append("bwrap error")
    for d in ("/content", "/tmp", "/root"):
        want = f"DIR:{d}:absent" if d == "/content" and not content_mounted else f"DIR:{d}:0"
        got = [l for l in lines if l.startswith(f"DIR:{d}:")]
        if got != [want]:
            fails.append(f"want {want}, got {' | '.join(got) or 'no marker'}")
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
    return fails


def _probe(mode):
    """Run PROBE_CMD in a throwaway run folder; returns (passed, output + verdict line)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        content_mounted = _content_exists()
        out, rc = _run(PROBE_CMD, d, 60, OUT_BYTES, mode)
        fails = _probe_failures(out, rc, os.path.exists(os.path.join(d, "ok_here")), content_mounted)
    return not fails, out + "\nprobe: " + ("pass" if not fails else "FAIL: " + "; ".join(fails))


def startup_check() -> tuple[str, str]:
    """Pick the first sandbox mode whose probe passes (colab, then fallback) and return (probe text, mode).

    Raises RuntimeError without bwrap, without the mount point, or when no mode passes; the message lists every mode
    with its full probe text or launch error.
    """
    global _active_mode
    _active_mode = None
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap (bwrap) is required: no isolated sandbox, refusing to run agent commands")
    try:
        os.makedirs(WORKDIR, exist_ok=True)                            # mount point must exist on the read-only root
    except OSError as e:
        raise RuntimeError(f"cannot create the sandbox mount point {WORKDIR}: {e}") from e
    tried = []
    for mode, (pre, flags) in MODES.items():
        head = f"--- {mode} ({' '.join(pre + flags)})"
        if pre and not shutil.which(pre[0]):
            tried.append(f"{head}\nskipped: {pre[0]} not on PATH")
            continue
        try:
            ok, probe = _probe(mode)
        except OSError as e:
            tried.append(f"{head}\nlaunch failed: {type(e).__name__}: {e}")
            continue
        tried.append(f"{head}\n{probe}")
        if ok:
            _active_mode = mode
            return probe, mode
    raise RuntimeError("sandbox check failed (no isolated, network-free sandbox):\n" + "\n".join(tried))
