"""Where the data of this repository lies."""

import os

ROOT = os.environ.get("GOALRULE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def at(*parts):
    """a path inside the repository"""
    return os.path.join(ROOT, *parts)


def whole_file(path, text):
    """write a file in one go: after a crash the old one is there, or the new one, never a half"""
    with open(path + ".part", "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".part", path)
