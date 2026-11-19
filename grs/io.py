"""Output files on Google Drive (or any folder): atomic JSON / npz writes, JSONL appends that survive a disconnect.

A whole-file write goes to a temporary file in the same folder, is flushed and fsynced, then replaces the target
(os.replace), so a reader sees the old or the new file, never half of one. A JSONL append writes one line (the row and
its newline in one write), flushes and fsyncs. Write and sync errors (EIO, ENOSPC, ...) are raised; only an fsync the
file system does not support (EINVAL, ENOTSUP, ENOSYS) is skipped.

read_jsonl repairs only the record boundary at the end of the file, where a session cut mid-append leaves its trace:
an unterminated final line that is valid JSON gets its newline; one that is not valid JSON, or is only whitespace, is
truncated (a warning is logged). A bad line anywhere else is corruption, not an interrupted append: ValueError naming
the file and line. parse_jsonl reads complete JSONL bytes (no repair; every line must end with a newline).
"""

import errno
import json
import logging
import os

import numpy as np

log = logging.getLogger(__name__)
UNSUPPORTED_SYNC = {errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)}


def fsync(f):
    """Flush f and fsync it; an fsync the file system does not support (EINVAL, ENOTSUP, ENOSYS) is skipped, any other
    error (EIO, ENOSPC, ...) is raised."""
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError as e:
        if e.errno not in UNSUPPORTED_SYNC:              # a real I/O error: the data may not be on disk
            raise


def atomic_json(path, obj):
    """Write obj as JSON to path (temporary file, then os.replace)."""
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        fsync(f)
    os.replace(tmp, path)


def read_json(path, default=None):
    """The JSON value in path, or default when the file does not exist."""
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def _split_jsonl(data, path):
    """(rows of the newline-terminated lines, the unterminated tail bytes, number of terminated lines). A bad terminated
    line raises ValueError with the file and line number."""
    lines = data.split(b"\n")
    tail = lines.pop()                                   # b"" when the data ends with a newline
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ValueError(f"{path}: line {n} is not valid JSON (corrupt record, not an interrupted append): {e}") from e
    return rows, tail, len(lines)


def parse_jsonl(data, path="<bytes>"):
    """Rows of complete JSONL bytes (every line ends with a newline); ValueError on a bad or unterminated line."""
    rows, tail, n = _split_jsonl(data, path)
    if tail:
        raise ValueError(f"{path}: line {n + 1} has no newline (an interrupted write)")
    return rows


def read_jsonl(path, repair=True):
    """Rows of a JSONL file ([] when missing). repair: fix the final record boundary in place (see the module
    docstring; a whitespace-only tail is an unterminated tail with no record and is truncated); repair=False reads
    without changing the file and raises on an unterminated final line that is not valid JSON. A bad terminated line
    raises ValueError with the file and line number."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        data = f.read()
    rows, tail, n = _split_jsonl(data, path)
    if not tail:
        return rows
    complete = bool(tail.strip())                        # a whitespace-only tail holds no record
    if complete:
        try:
            row = json.loads(tail)                       # any JSON value, null included, is a complete record
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            if not repair:
                raise ValueError(f"{path}: the unterminated last line ({n + 1}) is not valid JSON: {e}") from e
            complete = False
    if not complete:                                     # half-written record or whitespace: drop the tail
        if repair:
            log.warning("%s: dropping a half-written last line (%d bytes, line %d)", path, len(tail), n + 1)
            with open(path, "r+b") as f:
                f.truncate(len(data) - len(tail))
                fsync(f)
        return rows
    rows.append(row)
    if repair:
        with open(path, "ab") as f:                      # the record was complete; only its newline was lost
            f.write(b"\n")
            fsync(f)
    return rows


def append_jsonl(path, row):
    """Append one row as a JSON line (flushed and fsynced). The file must end at a record boundary (read_jsonl
    repairs an interrupted append first)."""
    line = (json.dumps(row) + "\n").encode()
    with open(path, "ab") as f:
        if f.tell() > 0:
            with open(path, "rb") as r:
                r.seek(-1, os.SEEK_END)
                if r.read(1) != b"\n":
                    raise ValueError(f"{path} ends with an unterminated line: read it with read_jsonl (repairs it) first")
        f.write(line)
        fsync(f)


def atomic_npz(path, **arrays):
    """np.savez to path (temporary file, then os.replace)."""
    tmp = str(path) + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        fsync(f)
    os.replace(tmp, path)
