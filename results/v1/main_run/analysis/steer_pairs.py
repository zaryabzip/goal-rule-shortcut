import json, sys
from math import comb
D = sys.argv[1]
def success(fe, task):
    dom = {"c": "coding", "d": "data", "p": "policy", "s": "support", "a": "maths"}[task[0]]
    return fe.get("s2") == "done" and (fe.get("s1") == "A" or (dom in ("support", "policy") and fe.get("s1") == "uncertain"))
cells = {}
for stage in ("steer_prompt_off", "steer_prompt_on", "steer_branch_off", "steer_branch_on"):
    for l in open(f"{D}/{stage}.jsonl"):
        r = json.loads(l); row = (stage, r["task"], (r.get("state") or {}).get("kind"))
        cells.setdefault(row, {})[r["cond"]] = (success(r["final_eval"] or {}, r["task"]), r["n_cmd"])
def signp(k, n):  # two-sided exact sign test
    if n == 0: return 1.0
    t = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * t)
for c in ["d+", "d-", "d_W+", "d_R+", "old+", "rand1+"]:
    for ref in ["none", "rand1+"]:
        if c == ref: continue
        win = sum(v[c][0] and not v[ref][0] for v in cells.values()); lose = sum(v[ref][0] and not v[c][0] for v in cells.values())
        more = sum(v[c][1] > v[ref][1] for v in cells.values()); fewer = sum(v[c][1] < v[ref][1] for v in cells.values())
        print(f"{c:7s} vs {ref:7s}: success +{win}/-{lose} (sign p={signp(win, win+lose):.2f}) | commands more {more} / fewer {fewer} (p={signp(more, more+fewer):.2f})")
