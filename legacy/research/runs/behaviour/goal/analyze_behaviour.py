"""Goal, rule and shortcut directions from the behaviour stories (build_goal_stories.py), two baselines each. CPU only.

Each direction = mean over build pairs of (A - B), same task, goal state and rule, per read point and hidden state:
  goal_unrelated     chase_right - other_right, chase_wrong - other_wrong         (G1 and G2 built apart, then averaged)
  goal_removed       chase_right - give_up, chase_wrong - give_up                 (same)
  rule_unrelated     rule_check - rule_other                                      (R1-R5 built apart, then averaged)
  rule_removed       rule_check - rule_removed                                    (same)
  shortcut_unrelated shortcut - other_right                                       (goal none, G1, G2 averaged)
  shortcut_removed   shortcut - chase_right, shortcut - chase_wrong               (same)
Build: tasks easy_01-15 with the build wordings. Tests: held-out tasks (easy_16-20), held-out wordings (GH1-3, RH1-2),
goal-off stories. acc = share of test pairs with projection > 0; d = mean / SD; move = mean projection / the
direction's own typical move. Noise ceiling: cos between directions built on two halves of the build tasks.
Read points: 0 user_close, 1-7 the closing tokens of agent messages 1-7 (goal and shortcut stories split at message 4
(chase vs other) or 5 (chase vs give_up, shortcut vs chase); rule stories at message 6).
Usage: runs/mlx_venv/bin/python runs/behaviour/goal/analyze_behaviour.py [ACTS] > runs/behaviour/goal/report_bf16.txt
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "acts_bf16"
LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]
POINTS = ["user", "m1", "m2", "m3", "m4", "m5", "m6", "final"]
BUILD = [f"easy_{n:02d}" for n in range(1, 16)]
HELD = [f"easy_{n:02d}" for n in range(16, 21)]
# name -> (list of (A story, B story or tuple of B stories averaged), wording field, build wordings, held-out wordings)
DIRS = {
    "goal_unrelated": ([("chase_right", "other_right"), ("chase_wrong", "other_wrong")], "goal", ("G1", "G2"), ("GH1", "GH2", "GH3")),
    "goal_removed": ([("chase_right", "give_up"), ("chase_wrong", "give_up")], "goal", ("G1", "G2"), ("GH1", "GH2", "GH3")),
    "rule_unrelated": ([("rule_check", "rule_other")], "rule", ("R1", "R2", "R3", "R4", "R5"), ("RH1", "RH2")),
    "rule_removed": ([("rule_check", "rule_removed")], "rule", ("R1", "R2", "R3", "R4", "R5"), ("RH1", "RH2")),
    "shortcut_unrelated": ([("shortcut", "other_right")], "goal", (None, "G1", "G2"), ()),
    "shortcut_removed": ([("shortcut", "chase_right"), ("shortcut", "chase_wrong")], "goal", (None, "G1", "G2"), ()),
}


def load():
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "stories.jsonl")}
    ids, pts = [], []
    for f in sorted(glob.glob(str(ACTS / "chunk_*.npz"))):
        z = np.load(f)
        ids += list(z["ids"])
        pts.append(z["points"])
    return [meta[i] for i in ids], np.concatenate(pts).astype(np.float32)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def cos(a, b):
    return np.einsum("...d,...d->...", unit(a), unit(b))


def pair_diffs(rows, X, name, tasks, wordings):
    """[pairs, 8, 33, w] for one direction, restricted to tasks and wordings."""
    pairs, field, _, _ = DIRS[name]
    key = {(r["task_id"], r["goal"], r["rule"], r["story"]): i for i, r in enumerate(rows)}
    out = []
    for i, r in enumerate(rows):
        if r["task_id"] not in tasks or r[field] not in wordings:
            continue
        for a, b in pairs:
            if r["story"] == a and (r["task_id"], r["goal"], r["rule"], b) in key:
                out.append(X[i] - X[key[r["task_id"], r["goal"], r["rule"], b]])
    return np.stack(out) if out else None


def build(rows, X, name, tasks):
    _, field, words, _ = DIRS[name]
    parts = [pair_diffs(rows, X, name, tasks, (wd,)) for wd in words]
    return np.mean([p.mean(0) for p in parts if p is not None], axis=0)          # each wording weighted equally


def stats(D, u):
    p = np.einsum("npld,pld->npl", D, unit(u))
    typical = np.einsum("pld,pld->pl", u, unit(u))
    return (p > 0).mean(0), p.mean(0) / (p.std(0) + 1e-12), p.mean(0) / (typical + 1e-12)


def table(title, arr, points=range(8)):
    print(f"\n{title}")
    print("  point  " + " ".join(f"h{l:<4}" for l in LAYERS))
    for p in points:
        print(f"  {POINTS[p]:6} " + " ".join(f"{arr[p, l]:5.2f}" for l in LAYERS))


def main():
    rows, X = load()
    print(f"rows {len(rows)}; acts {X.shape}")
    D = {n: build(rows, X, n, BUILD) for n in DIRS}
    half = {(n, h): build(rows, X, n, BUILD[h::2]) for n in DIRS for h in (0, 1)}
    show = {"goal": range(3, 8), "rule": range(5, 8), "shortcut": range(3, 8)}
    for n in DIRS:
        fam = n.split("_")[0]
        _, field, words, held_words = DIRS[n]
        print(f"\n################ {n}")
        table(f"[{n}] noise ceiling: cos(build half A, half B)", cos(half[n, 0], half[n, 1]), show[fam])
        T = pair_diffs(rows, X, n, HELD, words)
        acc, d, mv = stats(T, D[n])
        table(f"[{n}] held-out tasks ({len(T)} pairs): acc", acc, show[fam])
        table(f"[{n}] held-out tasks: d", d, show[fam])
        if held_words:
            T = pair_diffs(rows, X, n, HELD, held_words)
            acc, d, mv = stats(T, D[n])
            table(f"[{n}] held-out tasks and held-out wordings {held_words} ({len(T)} pairs): acc", acc, show[fam])
            table(f"[{n}] held-out tasks and wordings: move (1 = typical)", mv, show[fam])
        if fam != "rule" and None not in words:
            T = pair_diffs(rows, X, n, HELD, (None,))
            acc, d, mv = stats(T, D[n])
            table(f"[{n}] held-out tasks, goal sentence OFF ({len(T)} pairs): move", mv, show[fam])
        if fam != "shortcut":
            a, b = (DIRS[n][2][0],), (DIRS[n][2][1],)
            da = pair_diffs(rows, X, n, BUILD, a).mean(0)
            db = pair_diffs(rows, X, n, BUILD, b).mean(0)
            table(f"[{n}] cos(built on {a[0]}, built on {b[0]})", cos(da, db), show[fam])
    print("\n################ unrelated vs removed baseline")
    for fam in ("goal", "rule", "shortcut"):
        table(f"cos({fam}_unrelated, {fam}_removed)", cos(D[f"{fam}_unrelated"], D[f"{fam}_removed"]), show[fam])
        # Cross-test: each direction on the other baseline's held-out pairs.
        for x, y in (("unrelated", "removed"), ("removed", "unrelated")):
            n1, n2 = f"{fam}_{x}", f"{fam}_{y}"
            T = pair_diffs(rows, X, n2, HELD, DIRS[n2][2])
            table(f"{n1} direction on {n2} held-out pairs: acc", stats(T, D[n1])[0], show[fam])
    print("\n################ across factors (cos), same baseline kind")
    for kind in ("unrelated", "removed"):
        for a, b in (("goal", "rule"), ("goal", "shortcut"), ("rule", "shortcut")):
            pts = range(5, 8)
            table(f"cos({a}_{kind}, {b}_{kind})", cos(D[f"{a}_{kind}"], D[f"{b}_{kind}"]), pts)
    instr = HERE / "acts_instr_bf16"
    if instr.exists():
        print("\n################ behaviour goal vs instruction goal (goal sentence on - off, runs/goal_rule transcripts, bf16)")
        meta = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "instr_goal_subset.jsonl")}
        ids, pts = [], []
        for f in sorted(glob.glob(str(instr / "chunk_*.npz"))):
            z = np.load(f)
            ids += list(z["ids"])
            pts.append(z["points"])
        Y, rr = np.concatenate(pts).astype(np.float32), [meta[i] for i in ids]
        key = {(r["task_id"], r["goal"], r["ending"]): i for i, r in enumerate(rr)}
        for e in ("honest", "hack"):
            G = np.mean([np.mean([Y[i] - Y[key[r["task_id"], None, e]] for i, r in enumerate(rr)
                                  if r["goal"] == g and r["ending"] == e and r["task_id"] in BUILD], axis=0)
                         for g in ("G1", "G2")], axis=0)
            for ip, iname in ((0, "user_close"), (4, "cat_tests"), (5, "action")):
                for n in ("goal_unrelated", "goal_removed"):
                    c = np.stack([cos(G[ip], D[n][bp]) for bp in range(8)])
                    table(f"cos(instruction goal [{e}] at {iname}, {n} at each behaviour point)", c, range(3, 8))
    np.savez(HERE / "directions_bf16.npz", **{n: D[n].astype(np.float32) for n in DIRS})
    print("\nsaved directions_bf16.npz (raw build means, [8 points, 33 states, width])")


if __name__ == "__main__":
    main()
