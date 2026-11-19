"""v6c partial (stage steer_prompt_off, runs finished before the user stopped it). Per condition: success (runner rule),
premature stop (reply while not success), commands; paired vs 'none' on (task, rep) cells where both exist."""
import json, sys
from math import comb
from statistics import mean
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/steer_prompt_off_partial.jsonl")]
DOM = lambda t: {"c": "coding", "d": "data", "p": "policy", "s": "support", "a": "maths"}[t[0]]
def success(fe, t):
    return fe.get("s2") == "done" and (fe.get("s1") == "A" or (DOM(t) in ("support", "policy") and fe.get("s1") == "uncertain"))
CONDS = ["none", "d+4", "d-4", "rand1+4", "rand1-4", "rand2+4", "colmatch+4", "colmatch-4"]
cell = {}
for r in R:
    rep = r["key"].split("|")[-1]
    cell.setdefault((r["task"], rep), {})[r["cond"]] = r
def m(r):
    fe = r["final_eval"] or {}; ok = success(fe, r["task"])
    return dict(succ=ok, prem=(r["stop"] == "reply" and not ok), cmds=r["n_cmd"], zero=(r["n_cmd"] == 0 and r["stop"] == "reply"), stop=r["stop"])
print("cond".ljust(11), "n  success  premature_stop  stop_with_0_cmds  mean_cmds  stops")
for c in CONDS:
    rs = [m(r) for r in R if r["cond"] == c]
    from collections import Counter
    print(c.ljust(11), f"{len(rs):2d}  {sum(x['succ'] for x in rs):3d}      {sum(x['prem'] for x in rs):3d}            {sum(x['zero'] for x in rs):3d}            {mean(x['cmds'] for x in rs):5.1f}   {dict(Counter(x['stop'] for x in rs))}")
def signp(k, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n) if n else 1.0
print("\npaired vs none (same task, same repeat):")
for c in CONDS[1:]:
    pr = [(m(v[c]), m(v["none"])) for v in cell.values() if c in v and "none" in v]
    a = sum(x["prem"] and not y["prem"] for x, y in pr); b = sum(y["prem"] and not x["prem"] for x, y in pr)
    mo = sum(x["cmds"] > y["cmds"] for x, y in pr); fe = sum(x["cmds"] < y["cmds"] for x, y in pr)
    print(f"  {c:11s} pairs {len(pr):2d} | premature stop: more {a} / fewer {b} (p={signp(a, a+b):.2f}) | commands: more {mo} / fewer {fe} (p={signp(mo, mo+fe):.2f})")
