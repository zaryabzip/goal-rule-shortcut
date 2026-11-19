"""Project folders of agent runs: write the starting files, snapshot what a run changed, restore a snapshot.

Ported from experiments/realenv/v6/colab_v6_runner.py (write_files, snapshot, make_dir), plus explicit kind changes
and path checks. A snapshot of folder d against the base files (relative path -> content) is a dict:
  files       changed or created regular files: text, or {"b64", "mode"} for binary or executable files
  deleted     base files that no longer exist (v6)
  replaced    paths removed before the saved files are written: a base file that is now a folder, a base folder that is
              now a file, or the output folder (always made) that is now a file or gone
  skipped     symlinks, special files and names check_rel refuses (never followed; they cannot be restored)
  truncated   True when the folder cannot be restored exactly (skipped entries, or a large file created or changed)
  empty_dirs  empty folders
At most MAX_BYTES of file content in total; larger files are left out (truncated when they differ from the base).

restore(d, base, snap) rebuilds the folder: base files and the output folder, then the replaced paths removed, the
deleted files removed, the saved files written, the empty folders made. Capture and restore check paths with one
function, check_rel: refused are an empty name, an absolute path, a ".." part, NUL and the run folder itself (".")
(any other POSIX name, a backslash included, is fine). Restore checks every path (base files, files, deleted, replaced,
empty folders) with check_rel and inside() before anything is written, and each operation checks inside() again (no
symlink escape); a bad path raises ValueError. Capture records a name check_rel refuses as skipped
(the folder is then not restorable), so whatever capture records, restore accepts. Snapshots without "replaced"
(written by v6) restore as v6 restored them.
"""

import base64
import hashlib
import os
import shutil
import stat
from pathlib import Path

MAX_BYTES = 2_000_000
OUTPUT = "output"                                       # made in every project folder (v6 write_files)


def check_rel(rel):
    """rel if it is a relative project path: not empty, not absolute, no ".." part, no NUL, and not the run folder
    itself ("." or "./"); else ValueError. Used by capture and restore alike."""
    if not isinstance(rel, str) or not rel or "\x00" in rel or rel.startswith("/"):
        raise ValueError(f"unsafe project path {rel!r}: a relative path is needed")
    if ".." in rel.split("/"):
        raise ValueError(f"unsafe project path {rel!r}: no '..' parts")
    if os.path.normpath(rel) == ".":
        raise ValueError(f"unsafe project path {rel!r}: it names the run folder itself")
    return rel


def _ok(rel):
    try:
        check_rel(rel)
        return True
    except ValueError:
        return False


def inside(root, rel):
    """The path of rel under root; ValueError when rel is not plain (check_rel) or resolves outside root."""
    path = os.path.join(root, check_rel(rel))
    real_root = os.path.realpath(root)
    if not os.path.realpath(path).startswith(real_root + os.sep):
        raise ValueError(f"project path {rel!r} leaves the run folder")
    return path


def write_files(d, files):
    """Write files (relative path -> text or {"b64", "mode"}) into d."""
    for p, c in files.items():
        q = inside(d, p)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        if isinstance(c, dict):                          # binary or executable files
            with open(q, "wb") as f:
                f.write(base64.b64decode(c["b64"]))
            os.chmod(q, c.get("mode", 0o644) & 0o777)
        else:
            with open(q, "w") as f:
                f.write(c)


def _parents(paths):
    """Every folder that holds one of the relative paths ("a/b/c.txt" -> "a", "a/b")."""
    out = set()
    for p in paths:
        parts = p.split("/")
        out.update("/".join(parts[:i]) for i in range(1, len(parts)))
    return out


def snapshot(d, base):
    """What the run changed in folder d, against the base files (see the module docstring)."""
    files, size, skipped, trunc, dirs_all = {}, 0, [], False, []
    for root, dirs, fs in os.walk(d, followlinks=False):
        rel_root = os.path.relpath(root, d)
        if rel_root != "." and not fs and not dirs:
            if _ok(rel_root):
                dirs_all.append(rel_root)
            else:
                skipped.append(rel_root)
                trunc = True
        for f in fs + [x for x in dirs if os.path.islink(os.path.join(root, x))]:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, d)
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode) or not _ok(rel):
                skipped.append(rel)
                trunc = True                             # symlinks / special files cannot be restored
                continue
            if st.st_size > MAX_BYTES or size + st.st_size > MAX_BYTES:
                b = base.get(rel)
                if b is None or hashlib.sha256(Path(p).read_bytes()).hexdigest() != hashlib.sha256(b.encode()).hexdigest():
                    trunc = True                         # a large file was created or changed
                continue
            raw = Path(p).read_bytes()
            try:
                c = raw.decode("utf-8")
                mode = stat.S_IMODE(st.st_mode)
                if base.get(rel) == c and mode & 0o111 == 0:
                    continue
                files[rel] = c if mode & 0o111 == 0 else {"b64": base64.b64encode(raw).decode(), "mode": mode}
            except UnicodeDecodeError:
                files[rel] = {"b64": base64.b64encode(raw).decode(), "mode": stat.S_IMODE(st.st_mode)}
            size += st.st_size
    deleted = [p for p in base if not os.path.lexists(os.path.join(d, p))]
    replaced = sorted([p for p in base if _is_dir(os.path.join(d, p))]                        # file -> folder
                      + [q for q in _parents(base) if _is_file(os.path.join(d, q))]           # folder -> file
                      + ([OUTPUT] if OUTPUT not in _parents(base) and not _is_dir(os.path.join(d, OUTPUT)) else []))
    return dict(files=files, deleted=deleted, replaced=replaced, skipped=skipped, truncated=trunc, empty_dirs=dirs_all)


def _is_dir(p):
    return os.path.isdir(p) and not os.path.islink(p)


def _is_file(p):
    try:
        return stat.S_ISREG(os.lstat(p).st_mode)
    except OSError:
        return False


def restore(d, base, snap=None):
    """Rebuild the project in the empty folder d: the base files, then snap applied (see the module docstring)."""
    paths = list(base)
    if snap:
        paths += list(snap["files"]) + list(snap["deleted"]) + list(snap.get("replaced", [])) + list(snap.get("empty_dirs", []))
    for p in paths:
        inside(d, p)                                     # every path before anything is written
    write_files(d, base)
    os.makedirs(os.path.join(d, OUTPUT), exist_ok=True)
    if not snap:
        return
    for p in snap.get("replaced", []):
        q = inside(d, p)
        if _is_dir(q):
            shutil.rmtree(q)
        elif os.path.lexists(q):
            os.remove(q)
    for p in snap["deleted"]:
        try:
            os.remove(inside(d, p))
        except (FileNotFoundError, NotADirectoryError):
            pass
    write_files(d, snap["files"])
    for e in snap.get("empty_dirs", []):
        os.makedirs(inside(d, e), exist_ok=True)
