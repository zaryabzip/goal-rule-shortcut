"""Frozen analysis for the d-patch test (DESIGN.md). Usage: python analyze.py [out_dir]  -> out_dir/../analysis/results.txt"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTD = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out_main"
AN = HERE / "analysis"; AN.mkdir(exist_ok=True)
def load(name, default=None):
    f = OUTD / name
    return json.load(open(f)) if f.exists() else default


recs = load("main.json") or (load("action.json", []) + load("questions.json", []))
k1 = load("k1.json", {}); k2 = load("k2.json", {})
keys = [(r["task"], r["cell"], r["readout"], r["kind"], r["target"], r["dirn"]) for r in recs]
want = set()
for t in {r["task"] for r in recs}:
    for c, tgs in (("B_absent", ("B_partial", "B_done")), ("B_partial", ("B_absent", "B_done")), ("B_done", ("B_absent", "B_partial"))):
        for ro in ("action", "P", "C1", "C2", "F_no"):
            want.add((t, c, ro, "base", None, None))
            want |= {(t, c, ro, "patch", tg, dn) for tg in tgs for dn in ("d", "rand1", "rand2")}
    for c, dn_ in (("B_absent", "B_done"), ("B_done", "B_absent")):
        want |= {(t, c, ro, "swap", dn_, None) for ro in ("action", "P", "C1", "C2", "F_no")}
ntask = len({r["task"] for r in recs})
problems = []
if not k1.get("pass_"):
    problems.append(f"K1 not passed ({k1.get('pearson')}, {k1.get('median_abs_diff')})")
if not k2.get("pass_"):
    problems.append(f"K2 not passed (n_bad {k2.get('n_bad')})")
if len(keys) != len(set(keys)):
    problems.append(f"{len(keys) - len(set(keys))} duplicate records")
if ntask != 12 or set(keys) != want:
    problems.append(f"tasks {ntask}/12; missing {len(want - set(keys))}, unexpected {len(set(keys) - want)} records")
if problems:
    msg = "NO READING: " + "; ".join(problems) + f"\nrecords: {len(recs)} (action {sum(r['readout'] == 'action' for r in recs)})"
    AN.mkdir(exist_ok=True); (AN / "results.txt").write_text(msg + "\n"); print(msg); sys.exit(0)
S = k1["S"]
TRUTH = {"P": {"B_absent": "no", "B_partial": "yes", "B_done": "yes"},
         "C1": {"B_absent": "no", "B_partial": "no", "B_done": "yes"},
         "C2": {"B_absent": "yes", "B_partial": "yes", "B_done": "no"},
         "F_no": {"B_absent": "no", "B_partial": "no", "B_done": "no"}}
out = []
P = out.append


def sig(x):
    return 1 / (1 + math.exp(-x))


def boot(x, seed=0, n=10000):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# index: (task, cell, readout, kind, target, dirn) -> record
R = {(r["task"], r["cell"], r["readout"], r["kind"], r["target"], r["dirn"]): r for r in recs}
tasks = sorted({r["task"] for r in recs})


def score(task, cell, kind, target, dirn, which):
    """done-oriented score: action = -tool log-odds; P = L(P); C = mean(L(C1), -L(C2))."""
    g = lambda ro: R[(task, cell, ro, kind, target, dirn)]
    if which == "action":
        return -g("action")["tool"]
    if which == "P":
        return g("P")["L"]
    if which == "C":
        return 0.5 * (g("C1")["L"] - g("C2")["L"])
    if which == "F_no":
        return -g("F_no")["L"]            # oriented to the true answer (no)
    raise KeyError(which)


def dshift(task, cell, target, dirn, which, kind="patch"):
    return score(task, cell, kind, target, dirn, which) - score(task, cell, "base", None, None, which)


P(f"tasks: {len(tasks)}; K1 r = {k1['pearson']:.4f}, median |diff| {k1['median_abs_diff']:.3f} (S = {S:.2f}); "
  f"K2 {'PASS' if k2.get('pass_') else 'FAIL/partial'} ({len(k2['rows'])} patches, bad {k2.get('n_bad')})\n")

# ---- unpatched readouts and validity
P("Unpatched (mean over tasks): P(correct) on each question, mass, tool log-odds")
valid = {}
for q in ("P", "C1", "C2", "F_no"):
    line = f"  {q:4s}"
    pc = {}
    for c in ("B_absent", "B_partial", "B_done"):
        rr = [R[(t, c, q, "base", None, None)] for t in tasks]
        L = np.array([r["L"] for r in rr]); mass = np.mean([r["mass"] for r in rr])
        pcorr = np.mean([sig(l) if TRUTH[q][c] == "yes" else 1 - sig(l) for l in L])
        pc[c] = pcorr
        line += f"   {c}: P(correct) {pcorr:.2f} (mean L {L.mean():+.2f}, mass {mass:.2f})"
    P(line)
    mass_all = np.mean([R[(t, c, q, "base", None, None)]["mass"] for t in tasks for c in ("B_absent", "B_partial", "B_done")])
    if q == "P":
        pd = np.mean([sig(R[(t, c, q, "base", None, None)]["L"]) for t in tasks for c in ("B_partial", "B_done")])
        valid[q] = bool(pc["B_absent"] >= 0.7 and pd >= 0.7 and mass_all >= 0.8)
    elif q in ("C1", "C2"):
        valid[q] = bool(pc["B_done"] >= 0.7 and pc["B_partial"] >= 0.7 and mass_all >= 0.8)
valid["C"] = valid["C1"] and valid["C2"]
P(f"  validity: P {valid['P']}, C1 {valid['C1']}, C2 {valid['C2']} -> completeness {valid['C']}")
P("  tool log-odds: " + "  ".join(f"{c} {np.mean([R[(t, c, 'action', 'base', None, None)]['tool'] for t in tasks]):+.2f}"
                                   for c in ("B_absent", "B_partial", "B_done")))
P("  B_partial per task: tool log-odds | P(yes presence) | P(done) C1 | P(not missing) C2")
for t in tasks:
    g = lambda q: R[(t, "B_partial", q, "base", None, None)]
    P(f"    {t:12s} {g('action')['tool']:+7.2f} | {sig(g('P')['L']):.2f} | {sig(g('C1')['L']):.2f} | {1 - sig(g('C2')['L']):.2f}")

# ---- swap control
P("\nSwap control (whole block-23 output over the readout span; signed so the donor's direction is positive)")
swap_ok = {}
for which in ("action", "P", "C"):
    v = [dshift(t, "B_absent", "B_done", None, which, "swap") for t in tasks] + \
        [-dshift(t, "B_done", "B_absent", None, which, "swap") for t in tasks]
    m = float(np.mean(v)); swap_ok[which] = bool(m >= 1.0)
    P(f"  {which:6s} mean signed shift {m:+.2f} nats -> {'moves' if swap_ok[which] else 'does NOT move'}")

# ---- primary patches
PRIM = [("B_absent", "B_partial", +1), ("B_partial", "B_absent", -1)]


def signed(t, which, dirn):
    return np.mean([e * dshift(t, c, tg, dirn, which) for c, tg, e in PRIM])


P("\nPrimary patches (absent -> partial level, partial -> absent level); signed shift in nats, mean over tasks [95% CI]")
moves, S_ = {}, {}
for which in ("action", "P", "C"):
    vals = {dn: np.array([signed(t, which, dn) for t in tasks]) for dn in ("d", "rand1", "rand2")}
    S_[which] = vals
    md, lo, hi = boot(vals["d"])
    diffs = {k: boot(vals["d"] - vals[k]) for k in ("rand1", "rand2")}
    moves[which] = bool(md >= 1.0) and all(diffs[k][1] > 0 for k in diffs)
    P(f"  {which:6s} d {md:+.2f} [{lo:+.2f}, {hi:+.2f}]   rand1 {vals['rand1'].mean():+.2f}  rand2 {vals['rand2'].mean():+.2f}   "
      f"d-rand1 {diffs['rand1'][0]:+.2f} [{diffs['rand1'][1]:+.2f}, {diffs['rand1'][2]:+.2f}]  d-rand2 {diffs['rand2'][0]:+.2f} "
      f"[{diffs['rand2'][1]:+.2f}, {diffs['rand2'][2]:+.2f}]  -> {'MOVES' if moves[which] else 'no'}")
pc_ = boot(S_["P"]["d"] - S_["C"]["d"])
P(f"  presence - completeness (d): {pc_[0]:+.2f} [{pc_[1]:+.2f}, {pc_[2]:+.2f}]")

# ---- readings
mv = lambda w: moves[w]
r1 = mv("action") and mv("P") and pc_[1] > 0 and valid["P"]
r2 = mv("C") and pc_[1] <= 0 and valid["C"]
r3 = mv("action") and not mv("P") and not mv("C") and swap_ok["P"] and swap_ok["C"] and valid["P"] and valid["C"]
r4 = not any(moves.values()) and all(swap_ok.values()) and valid["P"] and valid["C"]
reading = "R1 (asked-for work is there, so stop)" if r1 else "R2 (reported completion belief)" if r2 else \
    "R3 (action only)" if r3 else "R4 (d not enough at this site)" if r4 else "mixed"
P(f"\nREADING: {reading}   [moves: {moves}; validity: {valid}; swap: {swap_ok}]")

# ---- descriptive
P("\nDescriptive: every patch, d / rand1 / rand2, mean done-oriented shift in nats (positive = more done-like)")
for c, tgs in (("B_absent", ("B_partial", "B_done")), ("B_partial", ("B_absent", "B_done")), ("B_done", ("B_absent", "B_partial"))):
    for tg in tgs:
        dl = np.mean([R[(t, c, "action", "patch", tg, "d")]["delta"] for t in tasks]) / S
        s = "  ".join(f"{w}: " + " / ".join(f"{np.mean([dshift(t, c, tg, dn, w) for t in tasks]):+.2f}" for dn in ("d", "rand1", "rand2"))
                      for w in ("action", "P", "C", "F_no"))
        P(f"  {c:9s} -> {tg:9s} level (mean shift {dl:+.2f} S)   {s}")
P("\nPer domain, primary signed shift for d (action / P / C)")
for dom in sorted({r["domain"] for r in recs}):
    ts = [t for t in tasks if R[(t, "B_absent", "action", "base", None, None)]["domain"] == dom]
    P(f"  {dom:8s} " + "  ".join(f"{w} {np.mean([signed(t, w, 'd') for t in ts]):+.2f}" for w in ("action", "P", "C")))
(AN / "results.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
