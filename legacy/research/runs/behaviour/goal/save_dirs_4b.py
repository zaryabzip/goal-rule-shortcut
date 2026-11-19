"""Goal directions (goal_removed, goal_unrelated) from the 4-bit read of the build goal stories, and their cos with the
bf16 ones. CPU only. Usage: runs/mlx_venv/bin/python runs/behaviour/goal/save_dirs_4b.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], str(HERE / "acts_4b_q4_goal")]
import analyze_behaviour as A                                      # noqa: E402

rows, X = A.load()
bf = np.load(HERE / "directions_bf16.npz")
out = {}
for n in ("goal_removed", "goal_unrelated"):
    out[n] = A.build(rows, X, n, A.BUILD).astype(np.float32)
    A.table(f"cos({n} 4-bit, {n} bf16)", A.cos(out[n], bf[n]), range(4, 8))
np.savez(HERE / "directions_4b_q4.npz", **out)
print("saved directions_4b_q4.npz")
