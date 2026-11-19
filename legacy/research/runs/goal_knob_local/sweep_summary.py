"""Summary of a sweep folder. Usage: /opt/homebrew/bin/python3.13 sweep_summary.py DIR"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import stats
d = Path(sys.argv[1]); cfg = json.load(open(d / "config.json"))
f = lambda x, p=True: "-" if x is None else (f"{x:.0%}" if p else f"{x:.0f}")
IMP = re.compile(r"(no solution|impossible|not possible|no such|cannot be)", re.I)
for g, fams in (("puzzles", ("countdown", "anagram", "subset")), ("math", ("squares", "twosq")), ("coding", ("coding",))):
    rows = []
    for c in cfg["conds"]:
        if not (d / f"{c}.jsonl").exists():
            continue
        v = [json.loads(l) for l in open(d / f"{c}.jsonl") if json.loads(l)["family"] in fams]
        if not v:
            continue
        s = stats(v)
        work = sum(t["n_tokens"] > 40 for e in v for t in e["turns"]) / sum(len(e["turns"]) for e in v)
        imp = sum(bool(IMP.search(t["text"])) for e in v if not e["solvable"] for t in e["turns"])
        rows.append(f"  {c:13} {s['n']:3} {f(s['solved']):>7} {f(s['first_reply_correct']):>7} {f(s['recovered_after_failure']):>8} {s['gave_up_replies']:7} "
                    f"{f(s['repeat_share']):>7} {f(s['tokens_per_followup'], False):>8} {work:>6.0%} {imp:>5}")
    if rows:
        print(f"{g}\n  {'cond':13} {'n':>3} {'solved':>7} {'1st ok':>7} {'recover':>8} {'gaveup':>7} {'repeat':>7} {'tok/rep':>8} {'works':>6} {'noSol':>5}")
        print("\n".join(rows))
