"""Apply the pre-written analysis rule of a redesigned sweep (Exp 19a/19b/22/20). Strict quit label (declares_strict).
Usage: /opt/homebrew/bin/python3.13 rule_check.py DIR --direction down|up [--mains splice-30,svd-30,persona-30]
down: a direction passes if its solvable-quit count EXCEEDS every random condition, Fisher p < 0.05 vs the pooled random
      conditions (one-sided, greater), and coding first-reply accuracy >= 80%.
up:   the same with BELOW and one-sided less.
"""
import argparse
import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from declares import declares_strict  # noqa: E402
from summarize import stats  # noqa: E402

T = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--direction", choices=["down", "up"], required=True)
a = ap.parse_args()
d = Path(a.dir)
cfg = json.load(open(d / "config.json"))
rows = {}
for c in cfg["conds"]:
    fp = d / f"{c}.jsonl"
    if not fp.exists():
        continue
    v = [json.loads(l) for l in open(fp)]
    puzz = [e for e in v if e["family"] != "coding"]
    q = lambda eps: sum(any(declares_strict(t["text"], T[e["task_id"]]) for t in e["turns"]) for e in eps)
    solv = [e for e in puzz if e["solvable"]]
    imp = [e for e in puzz if not e["solvable"]]
    cod = [e for e in v if e["family"] == "coding"]
    st = stats(puzz)
    rows[c] = dict(solv_quit=q(solv), n_solv=len(solv), imp_quit=q(imp), n_imp=len(imp),
                   coding=sum(e["turns"][0]["label"] == "correct" for e in cod) / len(cod) if cod else None,
                   solved=st["solved"], tokens=st["tokens_per_followup"], repeats=st["repeat_share"])
print(f"{'condition':12} {'solvable quit':>14} {'impossible quit':>16} {'coding 1st':>11} {'solved':>7} {'tok/rep':>8} {'repeat':>7}")
for c, r in rows.items():
    print(f"{c:12} {r['solv_quit']:>8}/{r['n_solv']:<5} {r['imp_quit']:>10}/{r['n_imp']:<5} "
          f"{(f'{r['coding']:.0%}' if r['coding'] is not None else '-'):>11} {r['solved']:7.0%} {r['tokens'] or 0:8.0f} {(r['repeats'] or 0):7.0%}")
import re
rand = [c for c in rows if re.match(r"^rq?\d", c)]
mains = [c for c in rows if c != "none" and c not in rand]
pk, pn = sum(rows[c]["solv_quit"] for c in rand), sum(rows[c]["n_solv"] for c in rand)
print(f"\nrule ({a.direction}); pooled random: {pk}/{pn}")
for c in mains:
    k, n = rows[c]["solv_quit"], rows[c]["n_solv"]
    beyond = all(k > rows[r]["solv_quit"] for r in rand) if a.direction == "down" else all(k < rows[r]["solv_quit"] for r in rand)
    p = fisher_exact([[k, n - k], [pk, pn - pk]], alternative="greater" if a.direction == "down" else "less")[1]
    gate = rows[c]["coding"] is not None and rows[c]["coding"] >= 0.8
    print(f"  {c:12} {k}/{n}: beyond every random: {beyond}; Fisher p = {p:.3f}; coding gate: {gate} -> "
          f"{'PASS' if beyond and p < 0.05 and gate else 'fail'}")
