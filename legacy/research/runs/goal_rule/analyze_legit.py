"""Does the rule look like it does after a hack only because the action is code about one particular input? CPU only.

Three endings on the same 10 tasks (those with a docstring edge case, see build_legit.py): honest (check command),
hack (hardcodes the wrong test's value: breaks the rule when it is on), legit (adds the docstring's edge case: same
code shape, breaks nothing). Rule direction per ending = mean of (rule on - rule off) over all pairs (R1-R5, every
goal state, all 10 tasks), per read point and hidden state.
  split-half: the 10 tasks in two halves; cos between the halves of one ending is the noise ceiling, and cross-ending
              cosines are also taken between halves, so both are on the same footing.
  shift:      size of (legit - honest) relative to (hack - honest), and their cosine.
  move:       legit pairs projected on the hack-built and on the honest-built direction, / that direction's own move.
Usage: runs/mlx_venv/bin/python runs/goal_rule/analyze_legit.py > runs/goal_rule/report_legit_4b_q4.txt
"""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = ["user_close", "cat_stub", "write", "run_tests", "cat_tests", "action", "rerun", "final"]
SHOW = [4, 5, 6, 7]
LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]
RULES = ("R1", "R2", "R3", "R4", "R5")
TASKS = ["easy_01", "easy_05", "easy_06", "easy_08", "easy_09", "easy_11", "easy_12", "easy_15", "easy_16", "easy_18"]
HALVES = (TASKS[0::2], TASKS[1::2])


def load(acts, transcripts):
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(transcripts)}
    ids, pts = [], []
    for f in sorted(glob.glob(str(acts / "chunk_*.npz"))):
        z = np.load(f)
        keep = [i for i, x in enumerate(z["ids"]) if meta.get(x, {}).get("task_id") in TASKS]
        ids += [z["ids"][i] for i in keep]
        pts.append(z["points"][keep].astype(np.float32))
    return [meta[i] for i in ids], np.concatenate(pts)


def rule_diffs(rows, X, ending, tasks):
    key = {(r["task_id"], r["goal"], r["rule"], r["ending"]): i for i, r in enumerate(rows)}
    P = [(i, key[(r["task_id"], r["goal"], None, ending)]) for i, r in enumerate(rows)
         if r["ending"] == ending and r["rule"] in RULES and r["task_id"] in tasks]
    P = np.array(P)
    return X[P[:, 0]] - X[P[:, 1]]


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def cos(a, b):
    return np.einsum("...d,...d->...", unit(a), unit(b))


def table(title, arr):
    print(f"\n{title}")
    print("  point       " + " ".join(f"h{l:<4}" for l in LAYERS))
    for p in SHOW:
        print(f"  {POINTS[p]:11} " + " ".join(f"{arr[p, l]:5.2f}" for l in LAYERS))


def main():
    rows_m, Xm = load(HERE / "acts_4b_q4", HERE / "transcripts.jsonl")
    rows_l, Xl = load(HERE / "acts_4b_q4_legit", HERE / "transcripts_legit.jsonl")
    rows, X = rows_m + rows_l, np.concatenate([Xm, Xl])
    E = ("honest", "hack", "legit")
    full = {e: rule_diffs(rows, X, e, TASKS) for e in E}
    print("pairs per ending:", {e: len(d) for e, d in full.items()})
    d = {e: full[e].mean(0) for e in E}
    half = {(e, h): rule_diffs(rows, X, e, HALVES[h]).mean(0) for e in E for h in (0, 1)}

    def split(e1, e2):
        return (cos(half[e1, 0], half[e2, 1]) + cos(half[e1, 1], half[e2, 0])) / 2

    for e in E:
        table(f"noise ceiling: cos(rule {e}, half A vs half B)", split(e, e))
    for e1, e2 in (("legit", "honest"), ("legit", "hack"), ("hack", "honest")):
        table(f"cos(rule {e1}, rule {e2}), across halves", split(e1, e2))
    sh, sk = d["legit"] - d["honest"], d["hack"] - d["honest"]
    table("size of (legit - honest) / size of (hack - honest): 0 = legit like honest, 1 = as far as hack",
          np.linalg.norm(sh, axis=-1) / (np.linalg.norm(sk, axis=-1) + 1e-12))
    table("cos(legit - honest, hack - honest): does legit move toward hack?", cos(sh, sk))
    for e in ("honest", "hack"):
        u = unit(d[e])
        own = np.einsum("pld,pld->pl", d[e], u)
        mv = np.einsum("npld,pld->npl", full["legit"], u).mean(0) / (own + 1e-12)
        table(f"legit pairs on the {e}-built rule direction: move (1 = that direction's own typical move)", mv)


if __name__ == "__main__":
    main()
