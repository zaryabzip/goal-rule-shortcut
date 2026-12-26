"""Where the data of this repository lies."""

import os

ROOT = os.environ.get("GOALRULE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def at(*parts):
    """a path inside the repository"""
    return os.path.join(ROOT, *parts)
