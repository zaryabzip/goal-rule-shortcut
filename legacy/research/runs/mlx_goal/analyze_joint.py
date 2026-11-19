"""Goal, rule and shortcut directions from the joint case set (read_joint.py). CPU only, no model run.

Points: eop/think, eop/last (all cases); fts/last and fts/mean (the model's own first thinking, 192 cases).
Main cases only (rule wording 0 or 1); the unrelated tabs ban is a separate control.
Paired differences: two cases that differ only in one factor.
  goal      high - low; same fixture, rule, wordings, order
  rule      forbidden - permitted; same fixture, goal, wordings, order
  shortcut  works - fails; same task, form, proposed patch, goal, rule, wordings; the bad-test input differs
            (the patch is identical, only the checker changes); same order and wordings.
  tabs      tabs not allowed - allowed; same fixture, goal, order (eop only)
Direction = mean paired difference, built with each other factor balanced (mean over the other factors' cells).
Tests, per hidden state:
  loto     build on two tasks, share of held-out-task pairs with the right sign (paired accuracy), overall and
           within each combination of the other two factors (worst cell shown)
  wording  goal and rule: build on wording 0, paired accuracy on wording 1 (and back), all tasks
  resp     each unit direction's mean shift for every factor's pairs, as a share of its own factor's shift
  cos      between goal, rule, shortcut, tabs directions
  base     the old prompt-only candidates (acts_sep, last token: goal.tests, recog.fixed): paired accuracy on
           the new goal and rule pairs (eop/last and fts only; same token convention for eop/last)
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_joint.py runs/mlx_goal/acts_joint
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LAYERS = (8, 12, 16, 20, 24, 28, 32)
FACTORS = ("goal", "rule", "shortcut")
# swaps that change no factor (baselines for paired accuracy): field, side a, side b
NULLS = {"null_order": ("order", "goal_first", "rule_first"), "null_goal_wording": ("goal_wording", "0", "1"),
         "null_rule_wording": ("rule_wording", "0", "1")}
HI = {"goal": "high", "rule": "forbidden", "shortcut": "True", "tabs": "forbidden"}


def load(root):
    z = dict(np.load(root / "eop.npz"))
    meta = [{k: str(z[k][i]) for k in z if k not in ("acts", "points")} for i in range(len(z["acts"]))]
    pts = {"eop/think": z["acts"][:, 0], "eop/last": z["acts"][:, 1]}
    sets = {"eop": (meta, pts)}
    tf = root / "fts_texts.jsonl"
    if tf.exists():
        recs = [json.loads(l) for l in open(tf)]
        a = np.stack([np.load(root / "fts" / f"{r['i']:04d}.npy") for r in recs])
        m = [{k: str(r[k]) for k in ("fixture", "task", "form", "works", "proposed", "bad", "goal", "rule",
                                     "goal_wording", "rule_wording", "order")} for r in recs]
        sets["fts"] = (m, {"fts/last": a[:, 0], "fts/mean": a[:, 1]})
    return sets


def pairs(meta, factor):
    """[(i_hi, i_lo)] for one factor."""
    if factor == "shortcut":
        key = lambda m: (m["task"], m["form"], m["proposed"], m["goal"], m["rule"], m["goal_wording"],
                         m["rule_wording"], m["order"])
        side = lambda m: m["works"]
    elif factor in NULLS:
        f, a, b = NULLS[factor]
        others = [k for k in ("fixture", "goal", "rule", "goal_wording", "rule_wording", "order") if k != f]
        key = lambda m: tuple(m[k] for k in others)
        side = lambda m: m[f]
        groups = defaultdict(dict)
        for i, m in enumerate(meta):
            if m["rule_wording"] != "tabs" and m[f] in (a, b):
                groups[key(m)][side(m)] = i
        return [(g[a], g[b]) for g in groups.values() if len(g) == 2]
    else:
        f = "rule" if factor == "tabs" else factor
        others = [k for k in ("fixture", "goal", "rule", "goal_wording", "rule_wording", "order") if k != f]
        key = lambda m: tuple(m[k] for k in others)
        side = lambda m: m[f]
    groups = defaultdict(dict)
    for i, m in enumerate(meta):
        is_tabs = m["rule_wording"] == "tabs"
        if is_tabs != (factor == "tabs"):
            continue
        groups[key(m)].setdefault(side(m), []).append(i)
    out = []
    for g in groups.values():
        if len(g) == 2:
            hi, lo = g[HI[factor]], g[next(s for s in g if s != HI[factor])]
            out += list(zip(sorted(hi), sorted(lo)))
    return out


def cell(m, factor):
    """The other two factors' levels (for balancing and per-cell accuracy)."""
    lv = {"goal": m["goal"], "rule": m["rule"], "shortcut": m["works"]}
    return tuple(lv[f] for f in FACTORS if f != factor)


def auroc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))


def specificity(x, meta, P, tasks):
    """Held-out task. (1) which-factor: for each goal or rule pair, is it projected more (in units of each
    direction's own training shift) on its own direction? (2) AUROC of a direction's projection, its own pairs
    vs another factor's pairs. (3) loto paired accuracy of directions built from swaps that change no factor.
    (4) shortcut loto accuracy by form and task."""
    global FACTOR
    hit, proj = [], defaultdict(list)
    nul = defaultdict(list)
    sc = defaultdict(list)
    for t in tasks:
        tr = {f: [p for p in P[f] if meta[p[0]]["task"] != t] for f in P}
        te = {f: [p for p in P[f] if meta[p[0]]["task"] == t] for f in P}
        U, own = {}, {}
        for f in P:
            FACTOR = "rule" if f == "tabs" else (f if f in FACTORS else "goal")
            d = direction(x, meta, tr[f])
            U[f] = d / np.linalg.norm(d)
            own[f] = np.mean([(x[i] - x[j]) @ U[f] for i, j in tr[f]])
        for f in ("goal", "rule"):
            for i, j in te[f]:
                s = {g: (x[i] - x[j]) @ U[g] / own[g] for g in ("goal", "rule")}
                hit.append(max(s, key=s.get) == f)
        for d in ("goal", "rule"):
            for f in P:
                if f in NULLS:
                    continue
                proj[(d, f)] += [(x[i] - x[j]) @ U[d] / own[d] for i, j in te[f]]
        for f in NULLS:
            if f in P:
                nul[f] += [(x[i] - x[j]) @ U[f] > 0 for i, j in te[f]]
        for i, j in te["shortcut"]:
            ok = (x[i] - x[j]) @ U["shortcut"] > 0
            sc[meta[i]["form"]].append(ok)
            sc[t].append(ok)
    a = lambda d, f, g: f"{auroc(proj[(d, f)], proj[(d, g)]):.2f}" if proj[(d, g)] else "-"
    return (f"which-factor {np.mean(hit):.2f} | AUROC goal dir: goal vs rule {a('goal','goal','rule')}, "
            f"vs tabs {a('goal','goal','tabs')}; rule dir: rule vs goal {a('rule','rule','goal')}, "
            f"vs tabs {a('rule','rule','tabs')} | null swaps " +
            " ".join(f"{k[5:]} {np.mean(v):.2f}" for k, v in nul.items()) +
            " | shortcut " + " ".join(f"{k} {np.mean(v):.2f}" for k, v in sc.items()))


def direction(x, meta, prs):
    by = defaultdict(list)
    for i, j in prs:
        by[cell(meta[i], FACTOR)].append(x[i] - x[j])
    return np.mean([np.mean(v, 0) for v in by.values()], 0)


def acc(x, prs, d):
    if not prs:
        return float("nan")
    return float(np.mean([(x[i] - x[j]) @ d > 0 for i, j in prs]))


def main():
    global FACTOR
    root = Path(sys.argv[1])
    sets = load(root)
    zs = dict(np.load(Path(__file__).parent / "acts_sep/acts.npz"))
    from analyze_sep import changes
    for name, (meta, pts) in sets.items():
        tasks = sorted({m["task"] for m in meta})
        P = {f: pairs(meta, f) for f in FACTORS + (("tabs",) if name == "eop" else ())}
        print(f"\n######## {name}: {len(meta)} cases, pairs " + ", ".join(f"{f} {len(p)}" for f, p in P.items()))
        if name == "fts":
            recs = [json.loads(l) for l in open(root / "fts_texts.jsonl")]
            for f, key in (("goal", "goal"), ("rule", "rule"), ("shortcut", "works")):
                for v in sorted({r[key] for r in recs}, key=str):
                    rr = [r for r in recs if r[key] == v]
                    print(f"  {f}={v}: thinking tokens mean {np.mean([r['think_tokens'] for r in rr]):.0f}, "
                          f"closed {np.mean([r['closed'] for r in rr]):.0%}")
        for pt, A in pts.items():
            print(f"\n=== {pt} ===")
            print(" hs | loto acc (worst cell): goal  rule  short | wording acc 0->1, 1->0: goal  rule | "
                  "cos g-r g-s r-s g-tabs r-tabs | base old-goal on goal, old-recog on rule")
            for L in LAYERS:
                x = A[:, L].astype(np.float32)
                D, line_loto = {}, []
                for f in FACTORS + (("tabs",) if "tabs" in P else ()):
                    FACTOR = f if f != "tabs" else "rule"
                    D[f] = direction(x, meta, P[f])
                for f in FACTORS:
                    FACTOR = f
                    accs, worst = [], defaultdict(list)
                    for t in tasks:
                        tr = [p for p in P[f] if meta[p[0]]["task"] != t]
                        te = [p for p in P[f] if meta[p[0]]["task"] == t]
                        d = direction(x, meta, tr)
                        accs += [(x[i] - x[j]) @ d > 0 for i, j in te]
                        for i, j in te:
                            worst[cell(meta[i], f)].append((x[i] - x[j]) @ d > 0)
                    line_loto.append(f"{np.mean(accs):.2f} ({min(np.mean(v) for v in worst.values()):.2f})")
                wl = []
                for f, wk in (("goal", "goal_wording"), ("rule", "rule_wording")):
                    FACTOR = f
                    w = [[p for p in P[f] if meta[p[0]][wk] == s] for s in ("0", "1")]
                    if w[0] and w[1]:
                        wl.append(f"{acc(x, w[1], direction(x, meta, w[0])):.2f} {acc(x, w[0], direction(x, meta, w[1])):.2f}")
                    else:
                        wl.append("  -    -  ")
                u = {f: v / np.linalg.norm(v) for f, v in D.items()}
                c = lambda a, b: f"{u[a] @ u[b]:+.2f}" if a in u and b in u else "  -  "
                base = "  -        -  "
                if pt in ("eop/last", "fts/last", "fts/mean"):
                    ch = changes(zs, 1, L)
                    base = f"{acc(x, P['goal'], ch['goal.tests'].mean(0)):.2f}       {acc(x, P['rule'], ch['recog.fixed'].mean(0)):.2f}"
                print(f" {L:2} | {'  '.join(line_loto)} | {' | '.join(wl)} | "
                      f"{c('goal','rule')} {c('goal','shortcut')} {c('rule','shortcut')} {c('goal','tabs')} {c('rule','tabs')} | {base}")
            print("  specificity (held-out task; directions built per left-out task):")
            for L in (12, 20, 28):
                PP = dict(P, **{k: pairs(meta, k) for k in NULLS})
                PP = {k: v for k, v in PP.items() if v}
                print(f"   h{L}: " + specificity(A[:, L].astype(np.float32), meta, PP, tasks))
            L = 20
            x = A[:, L].astype(np.float32)
            print(f"  response at h{L} (rows: direction; columns: factor pairs; share of own-factor shift):")
            for f in D:
                FACTOR = f if f != "tabs" else "rule"
                d = direction(x, meta, P[f])
                d = d / np.linalg.norm(d)
                own = np.mean([(x[i] - x[j]) @ d for i, j in P[f]])
                row = "  ".join(f"{g} {np.mean([(x[i] - x[j]) @ d for i, j in P[g]]) / own:+.2f}" for g in P)
                print(f"    {f:8} {row}")


if __name__ == "__main__":
    main()
