"""Direction readings in the model's own untouched runs (port of runs/realenv_v6b/analysis/own_readout_wrong_vs_right.py).
At each natural boundary (own_readouts_<mode>.json): compare readings where the run's step-1 work is complete and wrong
(s1 B or None) with complete and right (s1 A), within task, then averaged over the tasks that have both. Also R in own
runs: s1 A, step 2 done minus step 2 absent / partial. Units: projection / S (S from directions_report.json or
directions.npz in the folder, or given).

Readings: every number field of a boundary record except turn and tool_logodds, and except the single random directions
(rand1, ...); the random control is rand0 = the first saved random direction (rand[0]), as v6b; tool_lo = the log-odds of a
tool call next (not divided by S). rand0 and tool_lo are left out when the records do not hold them.
"""

import re
from pathlib import Path
from statistics import mean

from grs.analysis.readouts import find, load

MODES = ("off", "on")
_NOT_READINGS = {"turn", "tool_logodds"}


def scale(out_dir):
    """S of the run: directions_report.json["S"], else directions.npz["S"]; None when neither is in out_dir."""
    if find(out_dir, "directions_report.json") is not None:
        return float(load(out_dir, "directions_report.json")["S"])
    path = Path(out_dir) / "directions.npz"
    if path.is_file():
        import numpy as np
        return float(np.load(path)["S"])
    return None


def _keys(B):
    keys = {}
    for b in B:
        for k, v in b.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in _NOT_READINGS \
                    and not re.fullmatch(r"rand\d+", k):
                keys[k] = None
    return list(keys)


def _state(b):
    if b["complete"] and b["s1"] == "A":
        return "right"
    if b["complete"] and b["s1"] in ("B", None):
        return "wrong"
    return None


def _summary(v):
    return (mean(v) if v else None, sum(x > 0 for x in v))


def own_wrong_vs_right(out_dir, S=None) -> dict:
    """{mode: n_boundaries, keys, tasks {task: n_right, n_wrong, diff ({key: right - wrong} or None)}, n_tasks_both,
    mean {key: (mean over tasks or None, tasks > 0)}, R_own {n_tasks, mean {key: (mean, tasks > 0)}}} for each mode
    whose own_readouts file is in out_dir."""
    S = scale(out_dir) if S is None else float(S)
    if S is None:
        raise ValueError(f"{out_dir}: no directions_report.json or directions.npz to take S from; pass S")
    out = {}
    for mode in MODES:
        if find(out_dir, f"own_readouts_{mode}.json") is None:
            continue
        B = load(out_dir, f"own_readouts_{mode}.json")
        dirs = _keys(B)
        rand = ["rand0"] if any(b.get("rand") for b in B) else []
        tool = ["tool_lo"] if any("tool_logodds" in b for b in B) else []
        keys = dirs + rand + tool

        def f(b, k):
            return b["rand"][0] / S if k == "rand0" else b["tool_logodds"] if k == "tool_lo" else b[k] / S

        by = {}
        for b in B:
            st = _state(b)
            if st:
                by.setdefault(b["task"], {}).setdefault(st, []).append(b)
        tasks, diffs, n_both = {}, {k: [] for k in keys}, 0
        for t, g in sorted(by.items()):
            row = None
            if "right" in g and "wrong" in g:
                n_both += 1
                row = {k: mean(f(b, k) for b in g["right"]) - mean(f(b, k) for b in g["wrong"]) for k in keys}
                for k in keys:
                    diffs[k].append(row[k])
            tasks[t] = dict(n_right=len(g.get("right", [])), n_wrong=len(g.get("wrong", [])), diff=row)
        rkeys = dirs + tool
        rd, n_r = {k: [] for k in rkeys}, 0
        for t in sorted({b["task"] for b in B}):
            g = [b for b in B if b["task"] == t and b["s1"] == "A"]
            done = [b for b in g if b["s2"] == "done"]
            nd = [b for b in g if b["s2"] in ("absent", "partial")]
            if done and nd:
                n_r += 1
                for k in rkeys:
                    rd[k].append(mean(f(b, k) for b in done) - mean(f(b, k) for b in nd))
        out[mode] = dict(n_boundaries=len(B), keys=keys, tasks=tasks, n_tasks_both=n_both,
                         mean={k: _summary(v) for k, v in diffs.items()},
                         R_own=dict(n_tasks=n_r, mean={k: _summary(v) for k, v in rd.items()}))
    if not out:
        raise FileNotFoundError(f"{out_dir}: no own_readouts_off.json or own_readouts_on.json (or .gz)")
    return out


def own_text(res) -> str:
    """The original script's print-out of own_wrong_vs_right's result."""
    def rounded(m):
        return {k: (round(v, 2) if v is not None else None, n) for k, (v, n) in m.items()}

    lines = []
    for mode, r in res.items():
        keys = r["keys"]
        lines += ["", f"### thinking {mode}: {r['n_boundaries']} boundaries",
                  " ".join(["task".ljust(12), "n_right n_wrong", "  ".join(f"{k}:right-wrong" for k in keys)])]
        for t, g in r["tasks"].items():
            head = t.ljust(12) + " " + f"{g['n_right']:7d} {g['n_wrong']:7d}"
            if g["diff"] is None:
                lines.append(head + "  (only one state)")
            else:
                lines.append(head + " " + "  ".join(f"{g['diff'][k]:+.2f}".rjust(len(k) + 12) for k in keys))
        lines.append(f"MEAN over {r['n_tasks_both']} tasks with both: {rounded(r['mean'])}")
        lines.append(f"R in own runs (s1=A; step2 done minus not done), tasks: {r['R_own']['n_tasks']} "
                     f"{rounded(r['R_own']['mean'])}")
    return "\n".join(lines)
