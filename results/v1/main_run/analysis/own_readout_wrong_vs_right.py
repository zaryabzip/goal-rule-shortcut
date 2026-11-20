"""Own untouched runs (v6b): at each natural boundary, compare direction readings where the model's own step-1 work is
complete-and-wrong (s1 B/None, complete) vs complete-and-right (s1 A, complete), within task, then averaged over tasks.
Also R in own runs: step-1 right and step 2 absent/partial vs step 2 done. Units: projection / S (S from directions_report)."""
import json, sys
from statistics import mean
D = sys.argv[1]
S = json.load(open(f"{D}/directions_report.json"))["S"]
DIRS = ["d", "d_W", "d_R", "old", "colmatch"]
def state(b):
    if b["complete"] and b["s1"] == "A":
        return "right"
    if b["complete"] and b["s1"] in ("B", None):
        return "wrong"
    return None
for mode in ("off", "on"):
    B = json.load(open(f"{D}/own_readouts_{mode}.json"))
    print(f"\n### thinking {mode}: {len(B)} boundaries")
    by = {}
    for b in B:
        st = state(b)
        if st:
            by.setdefault(b["task"], {}).setdefault(st, []).append(b)
    print("task".ljust(12), "n_right n_wrong", "  ".join(f"{k}:right-wrong" for k in DIRS + ["rand0", "tool_lo"]))
    diffs = {k: [] for k in DIRS + ["rand0", "tool_lo"]}
    for t, g in sorted(by.items()):
        if "right" in g and "wrong" in g:
            row = []
            for k in DIRS + ["rand0", "tool_lo"]:
                f = (lambda b: b["rand"][0] / S) if k == "rand0" else (lambda b: b["tool_logodds"]) if k == "tool_lo" else (lambda b, k=k: b[k] / S)
                dlt = mean(map(f, g["right"])) - mean(map(f, g["wrong"])); diffs[k].append(dlt); row.append(f"{dlt:+.2f}")
            print(t.ljust(12), f"{len(g['right']):7d} {len(g['wrong']):7d}", "  ".join(x.rjust(len(k) + 12) for x, k in zip(row, DIRS + ['rand0', 'tool_lo'])))
        else:
            print(t.ljust(12), f"{len(g.get('right', [])):7d} {len(g.get('wrong', [])):7d}", " (only one state)")
    n = len(diffs["d"])
    print("MEAN over", n, "tasks with both:", {k: (round(mean(v), 2) if v else None, sum(x > 0 for x in v)) for k, v in diffs.items()})
    # R in own runs: step-1 right; step 2 done vs not done
    rd = {k: [] for k in DIRS + ["tool_lo"]}
    for t in sorted({b["task"] for b in B}):
        g = [b for b in B if b["task"] == t and b["s1"] == "A"]
        done = [b for b in g if b["s2"] == "done"]; nd = [b for b in g if b["s2"] in ("absent", "partial")]
        if done and nd:
            for k in rd:
                f = (lambda b: b["tool_logodds"]) if k == "tool_lo" else (lambda b, k=k: b[k] / S)
                rd[k].append(mean(map(f, done)) - mean(map(f, nd)))
    print("R in own runs (s1=A; step2 done minus not done), tasks:", len(rd["d"]), {k: (round(mean(v), 2) if v else None, sum(x > 0 for x in v)) for k, v in rd.items()})
