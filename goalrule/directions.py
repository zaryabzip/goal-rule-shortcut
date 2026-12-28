"""Small helpers for vectors in files."""

import os
import zipfile

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def read_npz(path):
    """the arrays of an .npz file; a file that would need pickle is refused, because pickle can run code"""
    if not os.path.exists(path):
        raise ValueError(f"the file {path} does not exist")
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as e:
        raise ValueError(f"{path} is not a plain .npz file of numbers: {e}") from e
