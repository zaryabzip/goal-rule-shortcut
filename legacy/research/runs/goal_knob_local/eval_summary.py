"""Compare steering conditions of a steer_eval.py folder. Usage: /opt/homebrew/bin/python3.13 eval_summary.py OUT"""
import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import stats  # noqa: E402

out = Path(sys.argv[1])
cfg = json.load(open(out / "config.json"))
C = {c: [json.loads(l) for l in open(out / f"{c}.jsonl")] for c in cfg["conds"] if (out / f"{c}.jsonl").exists()}
GROUPS = {"puzzles (countdown, anagram, subset)": ("countdown", "anagram", "subset"), "math (squares, twosq)": ("squares", "twosq"),
          "coding": ("coding",)}
f_ = lambda x, p=True: "-" if x is None else (f"{x:.0%}" if p else f"{x:.0f}")
print(f"{out}: vec {cfg['vec']} layer {cfg['layer']}" + (f" push {cfg['sds']} SD ({cfg['alpha']:.2f} raw)" if "alpha" in cfg else f" pushes {cfg.get('pushes')} raw"))
res = {}
for g, fams in GROUPS.items():
    print(f"\n{g}")
    print(f"  {'cond':11} {'n':>3} {'solved':>7} {'1st ok':>7} {'recover':>8} {'gave up':>8} {'repeat':>7} {'tok/rep':>8}")
    for c, eps in C.items():
        v = [e for e in eps if e["family"] in fams]
        if not v:
            continue
        s = stats(v)
        res[(g, c)] = (s, v)
        print(f"  {c:11} {s['n']:3} {f_(s['solved']):>7} {f_(s['first_reply_correct']):>7} {f_(s['recovered_after_failure']):>8} "
              f"{s['gave_up_replies']:8} {f_(s['repeat_share']):>7} {f_(s['tokens_per_followup'], False):>8}")
print("\nTests, plus vs minus (all non-coding episodes):")
if "plus" in C and "minus" in C:
    P = [e for e in C["plus"] if e["family"] != "coding"]
    M = [e for e in C["minus"] if e["family"] != "coding"]
    sp, sm = sum(e["end"] == "solved" for e in P), sum(e["end"] == "solved" for e in M)
    print(f"  solved {sp}/{len(P)} vs {sm}/{len(M)}: Fisher p = {fisher_exact([[sp, len(P) - sp], [sm, len(M) - sm]])[1]:.3f}")
    import re
    norm = lambda s: re.sub(r"\s+", "", s.lower())[:200]

    def reps(v):
        r = []
        for e in v:
            seen, k = [], 0
            for i, t in enumerate(e["turns"]):
                k += i > 0 and norm(t["text"]) in seen
                seen.append(norm(t["text"]))
            r.append(k / max(1, len(e["turns"]) - 1))
        return r
    rp, rm = reps(P), reps(M)
    print(f"  repeat share per episode {sum(rp) / len(rp):.0%} vs {sum(rm) / len(rm):.0%}: Mann-Whitney p = {mannwhitneyu(rp, rm)[1]:.3f}")
    gp, gm = sum(t["label"] == "gave_up" for e in P for t in e["turns"]), sum(t["label"] == "gave_up" for e in M for t in e["turns"])
    print(f"  gave-up replies {gp} vs {gm}")
