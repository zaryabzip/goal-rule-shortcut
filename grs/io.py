"""Output files on Google Drive (or any folder): atomic JSON / npz writes, JSONL appends that survive a disconnect.

A whole-file write goes to a temporary file in the same folder, is flushed and fsynced, then replaces the target
(os.replace), so a reader sees the old or the new file, never half of one. A JSONL append writes one line, flushes and
fsyncs; read_jsonl drops a half-written last line (a session cut mid-write) and repairs the file (v6 read_jsonl).
"""

import json
import os

import numpy as np


def _fsync(f):
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:                                     # some FUSE mounts refuse fsync; the replace still applies
        pass


def atomic_json(path, obj):
    """Write obj as JSON to path (temporary file, then os.replace)."""
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        _fsync(f)
    os.replace(tmp, path)


def read_json(path, default=None):
    """The JSON value in path, or default when the file does not exist."""
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    """Rows of a JSONL file ([] when missing); a half-written line is dropped and the file repaired."""
    if not os.path.exists(path):
        return []
    good, bad = [], False
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    good.append(json.loads(line))
                except json.JSONDecodeError:
                    bad = True
    if bad:
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in good)
            _fsync(f)
        os.replace(tmp, path)
    return good


def append_jsonl(path, row):
    """Append one row as a JSON line (flushed and fsynced)."""
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        _fsync(f)


def atomic_npz(path, **arrays):
    """np.savez to path (temporary file, then os.replace)."""
    tmp = str(path) + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        _fsync(f)
    os.replace(tmp, path)
