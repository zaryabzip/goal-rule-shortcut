"""Takes tokens and passwords out of the settings (environment variables) that this program was started with.

What a program was started with can be read from outside for as long as it runs: on macOS by every other program of the same user, and there the
sandbox cannot forbid it. So when a name looks like a token, the program starts itself once more without these variables and hands their values
over through a pipe. Then they stand in its memory only, and the libraries that need them (HF_TOKEN) still find them."""

import json
import os
import re
import sys

SECRET = re.compile(r"TOKEN|SECRET|PASSW|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIAL", re.I)
PIPE = "GOALRULE_HANDED_OVER"
MOST = 16000  # bytes that surely fit into a pipe that nobody reads yet


def secrets_in(names):
    return sorted(n for n in names if SECRET.search(n) and n != "TOKENIZERS_PARALLELISM")


def hide():
    """call it first of all. Comes back in the program that was started without the tokens"""
    fd = os.environ.pop(PIPE, None)
    if fd is not None:
        with os.fdopen(int(fd), encoding="utf-8") as f:
            os.environ.update(json.load(f))
        return
    found = [n for n in secrets_in(os.environ) if os.environ[n]]
    if not found or os.name != "posix":
        return
    keep = {n: os.environ[n] for n in sorted(found, key=lambda n: not n.startswith("HF"))}
    while len(text := json.dumps(keep).encode()) > MOST:
        keep.popitem()
    r, w = os.pipe()
    os.write(w, text)
    os.close(w)
    os.set_inheritable(r, True)
    env = {k: v for k, v in os.environ.items() if k not in found}
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], {**env, PIPE: str(r)})


def started_with(pid=None):
    """the names of the variables that a program (default: this one) was started with, as another program of the user can read them"""
    pid = pid or os.getpid()
    if sys.platform == "darwin":
        import ctypes

        n, buf = ctypes.c_size_t(1 << 20), ctypes.create_string_buffer(1 << 20)
        if ctypes.CDLL(None).sysctl((ctypes.c_int * 3)(1, 49, pid), 3, buf, ctypes.byref(n), None, 0):  # kern.procargs2
            return []
        argc, parts = int.from_bytes(buf.raw[:4], sys.byteorder), [x for x in buf.raw[4 : n.value].split(b"\0") if x]
        parts = parts[1 + argc :]
    else:
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                parts = f.read().split(b"\0")
        except OSError:
            return []
    return [x.split(b"=")[0].decode(errors="replace") for x in parts if b"=" in x]
