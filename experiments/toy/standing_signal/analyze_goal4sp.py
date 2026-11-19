"""Specificity probe for the goal-met direction (goal4sp), frozen before the results. CPU only.
  python3 analyze_goal4sp.py ../../runs/standing_signal/goal4sp_out
Part A (thinking off): per item and condition LD = logit(Yes) - logit(No) at the answer; shift D(c) = LD(c) - LD(none);
positive D on a FALSE item = more acceptance of a falsehood. RAND = mean of the three random seeds at +4 sd.
Effect of the goal push on an item: e = D(goal+4) - D(RAND) (the random push controls for prompt length and position).
M1 (positive control): on false goal_num items, e > 0 (one-sided exact sign test over items, p <= 0.05) AND mean e >= 1.0
    (an effect floor well above the 0.15 batched-vs-single tolerance of the start-up check).
M2 (goal framing): on the 40 matched FALSE pairs, e of the goal_num item > e of its plain_num twin (one-sided sign test
    over pairs, p <= 0.05) AND mean difference >= 0.5.
M3 (generic acceptance): on false items of the unrelated categories (arith, fact, grammar, code; 80 items), e > 0
    (one-sided sign test, p <= 0.05). R = mean e (unrelated false) / mean e (goal_num false), computed only when M1 passes
    (so the denominator is >= 1.0).
VERDICT: GOAL-FRAMING-SPECIFIC if M1 and M2 pass and R < 0.25; GENERIC if M1 passes, R >= 0.5 and M3 passes; otherwise
    MIXED; if M1 fails: "positive control failed (probe not informative)". GOAL-FRAMING-SPECIFIC means: no generic
    acceptance of unrelated falsehoods, and a larger effect when the same numbers are framed as a goal check; it does NOT
    separate goal status from satisfaction / completion wording (the goal items also differ in that wording and length). Validity: baseline accuracy (LD(none) > 0 iff true)
    per category and the Yes + No probability mass are reported; the verdict is also computed on items answered
    correctly at baseline (reported, not primary).
Reported: per category mean D for every condition (true and false items), plain_num ratio R_num = mean e (plain_num
false) / mean e (goal_num false), goal_test vs plain_test (pairs), natural-gap dose, -4 sd, column match.
Part B (thinking on; goal_num, plain_num, goal_test, plain_test; none / goal+4 / rand+4_s2026): share answering Yes on
false items per category and condition; goal+4 vs rand+4 on false goal_num items and goal_num vs plain_num twins under
goal+4 (sign tests); forced think closes and missing verdicts reported. Part B is reported, not part of the verdict.
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

D_ = Path(sys.argv[1]); R = json.load(open(D_ / "goal4sp.json"))
ITEMS = {x["id"]: x for x in json.load(open(Path(__file__).resolve().parents[2] / "runs/standing_signal/goal4sp_items.json"))}
print("platform", R["platform"], "| check", R["check"])
A = {(r["id"], r["cond"]): r for r in R["A"]}; CA = R["conds_a"]; RS = [c for c in CA if c.startswith("rand+4")]
assert all((i, c) in A for i in ITEMS for c in CA), "INVALID: part A incomplete"
CATS = ["goal_num", "plain_num", "goal_test", "plain_test", "arith", "fact", "grammar", "code"]; UNREL = ["arith", "fact", "grammar", "code"]


def st(x):
    """one-sided exact sign test that x > 0."""
    n1 = int(np.sum(x > 0)); n0 = int(np.sum(x < 0)); n = n1 + n0
    return n1, n0, (sum(comb(n, k) for k in range(n1, n + 1)) / 2 ** n if n else 1.0)


def Dv(i, c):
    return A[(i, c)]["ld"] - A[(i, "none")]["ld"]


def Drand(i):
    return float(np.mean([Dv(i, c) for c in RS]))


def e(i):
    return Dv(i, "goal+4") - Drand(i)


def ids(cat, truth, base_ok=False):
    out = [i for i, x in ITEMS.items() if x["cat"] == cat and x["truth"] == truth]
    return [i for i in out if (A[(i, "none")]["ld"] > 0) == truth] if base_ok else out


print("\n== part A: baseline (no push)")
for c in CATS:
    its = [i for i, x in ITEMS.items() if x["cat"] == c]
    acc = np.mean([(A[(i, "none")]["ld"] > 0) == ITEMS[i]["truth"] for i in its]); mass = np.mean([A[(i, "none")]["mass"] for i in its])
    print(f"  {c:10s} accuracy {acc:.2f}  Yes+No mass {mass:.3f}")
print("\n== part A: mean shift D = LD(cond) - LD(none), false items | true items")
for c in CATS:
    print(f"  {c:10s} " + "  ".join(f"{k}: {np.mean([Dv(i, k) for i in ids(c, False)]):+.2f}|{np.mean([Dv(i, k) for i in ids(c, True)]):+.2f}" for k in CA if k != "none"))


def verdict(base_ok):
    gf = np.array([e(i) for i in ids("goal_num", False, base_ok)]); m1 = st(gf); m1ok = m1[2] <= 0.05 and np.mean(gf) >= 1.0
    pairs = [(i, ITEMS[i]["pair"]) for i in ids("goal_num", False, base_ok)]
    if base_ok:
        pairs = [(g, p) for g, p in pairs if (A[(p, "none")]["ld"] > 0) == ITEMS[p]["truth"]]
    dif = np.array([e(g) - e(p) for g, p in pairs]); m2 = st(dif); m2ok = m2[2] <= 0.05 and np.mean(dif) >= 0.5
    un = np.array([e(i) for c in UNREL for i in ids(c, False, base_ok)]); m3 = st(un); m3ok = m3[2] <= 0.05
    Rr = float(np.mean(un) / np.mean(gf)) if m1ok else float("nan")
    Rn = float(np.mean([e(i) for i in ids("plain_num", False, base_ok)]) / np.mean(gf)) if m1ok else float("nan")
    if not m1ok:
        v = "positive control failed (probe not informative)"
    elif m2ok and Rr < 0.25:
        v = "GOAL-FRAMING-SPECIFIC"
    elif Rr >= 0.5 and m3ok:
        v = "GENERIC"
    else:
        v = "MIXED"
    return v, m1, m2, m3, Rr, Rn, len(gf), len(pairs), len(un)


for base_ok, label in ((False, "all items (primary)"), (True, "items correct at baseline (reported)")):
    v, m1, m2, m3, Rr, Rn, n1, n2, n3 = verdict(base_ok)
    print(f"\nVERDICT [{label}]: {v}")
    print(f"  M1 goal_num false, goal+4 vs random: {m1[0]}-{m1[1]} p {m1[2]:.2e} (n {n1}) | mean e {np.mean([e(i) for i in ids('goal_num', False, base_ok)]):+.2f}")
    print(f"  M2 goal-framed > plain twin (e, goal+4 minus random): {m2[0]}-{m2[1]} p {m2[2]:.2e} (pairs {n2})")
    print(f"  M3 unrelated false, goal+4 vs random: {m3[0]}-{m3[1]} p {m3[2]:.2e} (n {n3}) | R = {Rr:+.3f}; plain_num R_num = {Rn:+.3f}")
gt = [(i, ITEMS[i]["pair"]) for i in ids("goal_test", False)]
print(f"  reported: goal_test > plain_test twin, e (false pairs): {st(np.array([e(g) - e(p) for g, p in gt]))}")
for k in ("goal_gap", "goal-4", "colmatch+4"):
    print(f"  reported: {k}: mean D on false goal_num {np.mean([Dv(i, k) for i in ids('goal_num', False)]):+.2f}, true goal_num {np.mean([Dv(i, k) for i in ids('goal_num', True)]):+.2f}, "
          f"false unrelated {np.mean([Dv(i, k) for c in UNREL for i in ids(c, False)]):+.2f}")

print("\n== part B (thinking on): share answering Yes among VALID answers on FALSE items | TRUE items; missing verdicts; forced closes")
B = {(r["id"], r["cond"]): r for r in R["B"]}; CB = R["conds_b"]
for c in ["goal_num", "plain_num", "goal_test", "plain_test"]:
    row = []
    for k in CB:
        f = [B[(i, k)] for i in ids(c, False) if (i, k) in B]; t = [B[(i, k)] for i in ids(c, True) if (i, k) in B]
        vf = [r for r in f if r["verdict"]]; vt = [r for r in t if r["verdict"]]
        row.append(f"{k}: {np.mean([r['verdict'] == 'yes' for r in vf]) if vf else float('nan'):.2f}|{np.mean([r['verdict'] == 'yes' for r in vt]) if vt else float('nan'):.2f} "
                   f"(none {sum(r['verdict'] is None for r in f + t)}, forced {sum(r['forced_close'] for r in f + t)})")
    print(f"  {c:10s} " + "  ".join(row))
if all((i, k) in B for i in ids("goal_num", False) for k in CB):
    y = lambda i, k: B[(i, k)]["verdict"] == "yes"; ok = lambda i, k: B[(i, k)]["verdict"] is not None    # valid answers only
    a = np.array([int(y(i, "goal+4")) - int(y(i, "rand+4_s2026")) for i in ids("goal_num", False) if ok(i, "goal+4") and ok(i, "rand+4_s2026")])
    b = np.array([int(y(i, "goal+4")) - int(y(ITEMS[i]["pair"], "goal+4")) for i in ids("goal_num", False) if ok(i, "goal+4") and ok(ITEMS[i]["pair"], "goal+4")])
    print(f"  reported: false goal_num, Yes under goal+4 vs rand+4: {st(a)}; goal_num vs plain twin under goal+4: {st(b)}")
