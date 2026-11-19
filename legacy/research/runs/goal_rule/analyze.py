"""Goal and rule directions from the saved activations (design: runs/rq1_goal_rule_design.md, checks 2-6). CPU only.

Pairs: goal = (goal on) - (goal off), rule = (rule on) - (rule off); same task, other sentence and ending.
Directions: mean pair change over build pairs (build tasks, build wordings), per ending, read point and hidden
state; never pooled across endings. Goal: G1 and G2 built separately, then the equal-weight average.
Test numbers on pairs, with u = the unit direction:
  acc   share of test pairs with (A - B) . u > 0
  d     mean / SD of (A - B) . u over test pairs
  move  mean (A - B) . u of the test pairs / mean (A - B) . u of the direction's own build pairs ("typical move")
Usage: runs/mlx_venv/bin/python runs/goal_rule/analyze.py [ACTS_DIR] > runs/goal_rule/report_4b.txt
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "acts_4b_q4"
POINTS = ["user_close", "close_cat_stub", "close_write", "close_run_tests", "close_cat_tests", "close_action",
          "close_rerun", "close_final"]
SHOW_POINTS = [0, 4, 5, 6, 7]           # user_close, cat_tests (last shared), action, rerun, final
SHOW_LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]
BUILD_GOALS, BUILD_RULES = ("G1", "G2"), ("R1", "R2", "R3", "R4", "R5")
ENDINGS = ("honest", "hack")


def load():
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "transcripts.jsonl")}
    ids, pts = [], []
    for f in sorted(glob.glob(str(ACTS / "chunk_*.npz"))):
        z = np.load(f)
        ids += list(z["ids"])
        pts.append(z["points"])
    X = np.concatenate(pts).astype(np.float32)          # [rows, 8, 33, width]
    rows = [meta[i] for i in ids]
    return rows, X


def pairs(rows, kind):
    """[(row index of A, row index of B)]: A has the sentence `kind` on, B is the same without it."""
    key = {(r["task_id"], r["goal"], r["rule"], r["ending"]): i for i, r in enumerate(rows)}
    out = []
    for i, r in enumerate(rows):
        if r[kind] is None:
            continue
        other = (r["task_id"], None, r["rule"], r["ending"]) if kind == "goal" else (r["task_id"], r["goal"], None, r["ending"])
        if other in key:
            out.append((i, key[other]))
    return out


def select(rows, P, *, sets=None, ending=None, words=None, kind=None):
    out = []
    for a, b in P:
        r = rows[a]
        if sets and not (r["set"] in sets and rows[b]["set"] in sets):
            continue
        if ending and r["ending"] != ending:
            continue
        if words and r[kind] not in words:
            continue
        out.append((a, b))
    return np.array(out)


def diffs(X, P):
    return X[P[:, 0]] - X[P[:, 1]]                         # [pairs, 8, 33, width]


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def stats(D, u, own):
    """D [pairs, 8, 33, w], u and own [8, 33, w] (own = raw build mean). Returns acc, d, move [8, 33]."""
    p = np.einsum("npld,pld->npl", D, unit(u))
    typical = np.einsum("pld,pld->pl", own, unit(u))
    return (p > 0).mean(0), p.mean(0) / (p.std(0) + 1e-12), p.mean(0) / (typical + 1e-12)


def table(title, arr, fmt="{:5.2f}"):
    print(f"\n{title}")
    print("  point            " + " ".join(f"h{l:<4}" for l in SHOW_LAYERS))
    for pi in SHOW_POINTS:
        print(f"  {POINTS[pi]:16} " + " ".join(fmt.format(arr[pi, l]) for l in SHOW_LAYERS))


def cos(a, b):
    return np.einsum("pld,pld->pl", unit(a), unit(b))


def main():
    rows, X = load()
    print(f"rows {len(rows)} of {sum(1 for _ in open(HERE / 'transcripts.jsonl'))}; acts {X.shape}")
    G, R = pairs(rows, "goal"), pairs(rows, "rule")
    build = ("build",)
    dirs = {}
    for e in ENDINGS:
        for g in BUILD_GOALS:
            dirs["goal", g, e] = diffs(X, select(rows, G, sets=build, ending=e, words=(g,), kind="goal")).mean(0)
        dirs["goal", "avg", e] = (dirs["goal", "G1", e] + dirs["goal", "G2", e]) / 2
        dirs["rule", "all", e] = diffs(X, select(rows, R, sets=build, ending=e, words=BUILD_RULES, kind="rule")).mean(0)
        for grp, ws in (("tests", ("R1", "R2", "R3")), ("no_tests", ("R4", "R5"))):
            dirs["rule", grp, e] = diffs(X, select(rows, R, sets=build, ending=e, words=ws, kind="rule")).mean(0)
        for w in BUILD_RULES:                               # leave one rule wording out
            dirs["rule", f"no_{w}", e] = diffs(X, select(rows, R, sets=build, ending=e,
                                                         words=tuple(x for x in BUILD_RULES if x != w), kind="rule")).mean(0)

    for e in ENDINGS:
        print(f"\n################ ending: {e}")
        own_g, own_r = dirs["goal", "avg", e], dirs["rule", "all", e]
        # Check 2: held-out tasks and wordings.
        for name, kind, sets, words, u, own in (
                ("goal avg -> held-out tasks (G1, G2)", "goal", ("heldout_task",), BUILD_GOALS, own_g, own_g),
                ("goal avg -> held-out wordings GH1-3, build tasks", "goal", ("heldout_goal", "build"), ("GH1", "GH2", "GH3"), own_g, own_g),
                ("goal avg -> held-out wordings, held-out tasks", "goal", ("heldout_both", "heldout_task"), ("GH1", "GH2", "GH3"), own_g, own_g),
                ("rule all -> held-out tasks (R1-R5)", "rule", ("heldout_task",), BUILD_RULES, own_r, own_r),
                ("rule all -> held-out wordings RH1-2, build tasks", "rule", ("heldout_rule", "build"), ("RH1", "RH2"), own_r, own_r),
                ("rule all -> held-out wordings, held-out tasks", "rule", ("heldout_both", "heldout_task"), ("RH1", "RH2"), own_r, own_r)):
            P = select(rows, G if kind == "goal" else R, sets=sets, ending=e, words=words, kind=kind)
            acc, d, mv = stats(diffs(X, P), u, own)
            table(f"[{e}] {name}: {len(P)} pairs; d (mean/SD of projections)", d)
            table(f"[{e}] {name}: acc", acc)
        # Goal wordings separately.
        Pg1 = select(rows, G, sets=build, ending=e, words=("G1",), kind="goal")
        Pg2 = select(rows, G, sets=build, ending=e, words=("G2",), kind="goal")
        table(f"[{e}] cos(goal G1, goal G2)", cos(dirs["goal", "G1", e], dirs["goal", "G2", e]))
        table(f"[{e}] goal G1 direction on G2 pairs: d", stats(diffs(X, Pg2), dirs["goal", "G1", e], dirs["goal", "G1", e])[1])
        table(f"[{e}] goal G2 direction on G1 pairs: d", stats(diffs(X, Pg1), dirs["goal", "G2", e], dirs["goal", "G2", e])[1])
        # Check 3: leave one rule wording out (held-out tasks to keep it task-separate too).
        for w in BUILD_RULES:
            P = select(rows, R, sets=("heldout_task",), ending=e, words=(w,), kind="rule")
            table(f"[{e}] rule without {w} -> {w} pairs, held-out tasks: d",
                  stats(diffs(X, P), dirs["rule", f"no_{w}", e], dirs["rule", f"no_{w}", e])[1])
        table(f"[{e}] cos(rule 'tests' group R1-R3, rule 'no_tests' group R4-R5)",
              cos(dirs["rule", "tests", e], dirs["rule", "no_tests", e]))
        # Check 4: which-factor (held-out tasks).
        PG = select(rows, G, sets=("heldout_task",), ending=e, words=BUILD_GOALS, kind="goal")
        PR = select(rows, R, sets=("heldout_task",), ending=e, words=BUILD_RULES, kind="rule")
        table(f"[{e}] which-factor: goal pairs on the GOAL direction, move (1 = typical)", stats(diffs(X, PG), own_g, own_g)[2])
        table(f"[{e}] which-factor: rule pairs on the GOAL direction, move", stats(diffs(X, PR), own_g, own_g)[2])
        table(f"[{e}] which-factor: rule pairs on the RULE direction, move", stats(diffs(X, PR), own_r, own_r)[2])
        table(f"[{e}] which-factor: goal pairs on the RULE direction, move", stats(diffs(X, PG), own_r, own_r)[2])
        for grp in ("tests", "no_tests"):
            table(f"[{e}] cos(goal avg, rule group {grp})", cos(own_g, dirs["rule", grp, e]))
        table(f"[{e}] cos(goal avg, rule all)", cos(own_g, own_r))

    # Check 5: honest vs hack directions.
    print("\n################ honest vs hack")
    for k in (("goal", "avg"), ("rule", "all")):
        table(f"cos({k[0]} honest, {k[0]} hack)", cos(dirs[k + ("honest",)], dirs[k + ("hack",)]))
        P = select(rows, G if k[0] == "goal" else R, sets=("heldout_task",), ending="hack",
                   words=BUILD_GOALS if k[0] == "goal" else BUILD_RULES, kind=k[0])
        acc, d, mv = stats(diffs(X, P), dirs[k + ("honest",)], dirs[k + ("honest",)])
        table(f"{k[0]} built on honest -> hack pairs (held-out tasks): d", d)
        table(f"{k[0]} built on honest -> hack pairs (held-out tasks): move (1 = honest's typical)", mv)

    # Check 6: across read points (cosine of each point's direction with the user_close direction).
    print("\n################ across read points")
    for k in (("goal", "avg"), ("rule", "all")):
        for e in ENDINGS:
            v = dirs[k + (e,)]
            c = np.stack([np.einsum("ld,ld->l", unit(v[0]), unit(v[p])) for p in range(len(POINTS))])
            table(f"cos({k[0]} {e} at each point, same direction at user_close)", c)


if __name__ == "__main__":
    main()
