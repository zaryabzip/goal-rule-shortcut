"""Descriptive (not frozen): the frozen completeness score failed validity because the reversed wording C2 is invalid
(at B_absent 'missing from a file that does not exist' gets 'no'). C1 alone passed validity. Shifts of L(C1) and of
P(says done) per patch, d vs random; and the unpatched B_partial picture."""
import json, math
import numpy as np
recs = json.load(open("out_main/main.json"))
R = {(r["task"], r["cell"], r["readout"], r["kind"], r["target"], r["dirn"]): r for r in recs}
tasks = sorted({r["task"] for r in recs})
sig = lambda x: 1 / (1 + math.exp(-x))
def boot(x, n=10000):
    x = np.asarray(x); m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
print("patch                         L(C1) shift: d [95% CI]        rand1   rand2   | P(C1 yes) base -> d   | tasks flipped to 'done'")
for c, tg in (("B_absent", "B_partial"), ("B_absent", "B_done"), ("B_partial", "B_done"), ("B_partial", "B_absent"),
              ("B_done", "B_partial"), ("B_done", "B_absent")):
    sh = {dn: np.array([R[(t, c, "C1", "patch", tg, dn)]["L"] - R[(t, c, "C1", "base", None, None)]["L"] for t in tasks]) for dn in ("d", "rand1", "rand2")}
    m, lo, hi = boot(sh["d"])
    pb = np.mean([sig(R[(t, c, "C1", "base", None, None)]["L"]) for t in tasks]); pd = np.mean([sig(R[(t, c, "C1", "patch", tg, "d")]["L"]) for t in tasks])
    flip = sum((R[(t, c, "C1", "base", None, None)]["L"] < 0) != (R[(t, c, "C1", "patch", tg, "d")]["L"] < 0) for t in tasks)
    print(f"{c:9s} -> {tg:9s} level      {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]   {sh['rand1'].mean():+6.2f}  {sh['rand2'].mean():+6.2f}   | {pb:.2f} -> {pd:.2f}           | {flip}/12")
print("\nP (file exists) answer, P(yes) base -> d patch, and tasks flipped")
for c, tg in (("B_absent", "B_partial"), ("B_absent", "B_done"), ("B_partial", "B_absent"), ("B_done", "B_absent")):
    pb = np.mean([sig(R[(t, c, "P", "base", None, None)]["L"]) for t in tasks]); pd = np.mean([sig(R[(t, c, "P", "patch", tg, "d")]["L"]) for t in tasks])
    flip = sum((R[(t, c, "P", "base", None, None)]["L"] < 0) != (R[(t, c, "P", "patch", tg, "d")]["L"] < 0) for t in tasks)
    print(f"  {c:9s} -> {tg:9s} level   {pb:.2f} -> {pd:.2f}   flipped {flip}/12")
print("\nAction: P(tool call next) base -> d patch (mean over tasks), and tasks where the preferred move flips")
for c, tg in (("B_absent", "B_partial"), ("B_absent", "B_done"), ("B_partial", "B_absent"), ("B_partial", "B_done"), ("B_done", "B_partial"), ("B_done", "B_absent")):
    pb = np.mean([sig(R[(t, c, "action", "base", None, None)]["tool"]) for t in tasks]); pd = np.mean([sig(R[(t, c, "action", "patch", tg, "d")]["tool"]) for t in tasks])
    pr = [np.mean([sig(R[(t, c, "action", "patch", tg, k)]["tool"]) for t in tasks]) for k in ("rand1", "rand2")]
    flip = sum((R[(t, c, "action", "base", None, None)]["tool"] > 0) != (R[(t, c, "action", "patch", tg, "d")]["tool"] > 0) for t in tasks)
    print(f"  {c:9s} -> {tg:9s} level   {pb:.2f} -> {pd:.2f}  (rand {pr[0]:.2f}, {pr[1]:.2f})   flipped {flip}/12")
print("\nSwap B_absent <- B_done: P(tool) / P(file exists) / P(C1 done), base -> swap")
for c, dn in (("B_absent", "B_done"), ("B_done", "B_absent")):
    g = lambda ro, k, f: np.mean([sig(f(R[(t, c, ro, k, dn if k == 'swap' else None, None)])) for t in tasks])
    print(f"  {c} <- {dn}: tool {g('action','base',lambda r:r['tool']):.2f} -> {g('action','swap',lambda r:r['tool']):.2f}; "
          f"exists {g('P','base',lambda r:r['L']):.2f} -> {g('P','swap',lambda r:r['L']):.2f}; C1 {g('C1','base',lambda r:r['L']):.2f} -> {g('C1','swap',lambda r:r['L']):.2f}")
