"""Sandbox for the model's agent commands: bubblewrap with the run folder as /workspace/project (ported from v6).

Two modes cut the network:
- "colab": an outer `unshare --net --`, and /proc is an empty tmpfs inside a new PID namespace. On Colab (diagnosed
  18 Nov) bwrap's --unshare-net fails at loopback set-up (RTM_NEWADDR) and new proc mounts are denied.
- "fallback": bwrap's own --unshare-net and a real /proc, for hosts without a working outer unshare (a rented GPU box).

startup_check() must pass before run_cmd() runs anything; it picks the first mode whose probe passes.
"""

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

_active_mode = None                                                    # set by startup_check when a mode's probe passes


def sandbox_argv(cmd: str, run_dir: str, env: dict | None = None, mode: str = "colab") -> list[str]:
    """argv that runs cmd in bash with run_dir as /workspace/project; env None means ENVV."""
    if mode not in MODES:
        raise ValueError(f"unknown sandbox mode {mode!r}: use one of {list(MODES)}")
    pre, flags = MODES[mode]
    setenv = sum([["--setenv", k, v] for k, v in (ENVV if env is None else env).items()], [])
    return (pre + ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/content", "--tmpfs", "/tmp", "--tmpfs", "/root",
                   "--bind", run_dir, WORKDIR, "--dev", "/dev"] + flags
            + ["--die-with-parent", "--chdir", WORKDIR, "--clearenv"] + setenv + ["bash", "-c", LIMITS + cmd])


def _run(cmd, run_dir, timeout, out_bytes, mode):
    """v6 sb: run cmd in the sandbox; at most out_bytes of output are kept (the rest is drained); timeout kills the group."""
    argv = sandbox_argv(cmd, run_dir, None, mode=mode)
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    buf, end, timed = bytearray(), time.time() + timeout, False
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
    sel.close()
    if not timed:
        try:
            p.wait(timeout=max(0.1, end - time.time()))                   # stdout closed but the process may still run
        except subprocess.TimeoutExpired:
            timed = True
    if timed:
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


def _probe(mode):
    """v6 probe: /content hidden, network blocked, working dir is /workspace/project, writes reach the run folder."""
    with tempfile.TemporaryDirectory() as d:
        o, _ = _run("ls -A /content /tmp /root; python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\" "
                    "2>&1 | tail -1; pwd; touch ok_here", d, 60, OUT_BYTES, mode)
        ok = ("drive" not in o and WORKDIR in o and ("unreachable" in o or "Errno" in o) and "bwrap:" not in o
              and os.path.exists(d + "/ok_here"))
    return ok, o


def startup_check() -> tuple[str, str]:
    """Pick the first sandbox mode whose probe passes (colab, then fallback) and return (probe text, mode).

    Raises RuntimeError without bwrap or when no mode passes (the message holds every tried mode's probe text).
    """
    global _active_mode
    _active_mode = None
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap (bwrap) is required: no isolated sandbox, refusing to run agent commands")
    os.makedirs(WORKDIR, exist_ok=True)                                # mount point must exist on the read-only root
    tried = []
    for mode, (pre, flags) in MODES.items():
        if pre and not shutil.which(pre[0]):
            continue
        ok, probe = _probe(mode)
        tried.append((mode, " ".join(pre + flags), probe[-300:]))
        if ok:
            _active_mode = mode
            return probe, mode
    raise RuntimeError(f"sandbox check failed (no isolated, network-free sandbox): {tried}")
