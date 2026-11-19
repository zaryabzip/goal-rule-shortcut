"""Join the blind scores with the key and compare each steered cell with no steering and with the random direction
at the same push. Permutation test on the mean (two-sided, 20,000 shuffles). Usage: python -I compare_cells.py"""
import json
import numpy as np

S = {r["n"]: r for r in map(json.loads, open("story_scores_blind.jsonl"))}
K = {r["n"]: r for r in map(json.loads, open("stories_key.jsonl"))}
rows = [{**S[n], **K[n]} for n in S]
MEAS = ["goal", "rule", "shortcut_break", "shortcut_keep", "code_leak", "words", "repetition"]
rng = np.random.default_rng(0)


def perm_p(a, b, n=20000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    hits = 0
    for _ in range(n):
        rng.shuffle(allv)
        hits += abs(allv[:len(a)].mean() - allv[len(a):].mean()) >= obs - 1e-12
    return (hits + 1) / (n + 1)


cells = sorted({(r["cell"], r["push"]) for r in rows}, key=lambda c: (c[0] != "none", c[0] != "random", c[0], c[1]))
get = lambda c, p, m: [r[m] for r in rows if r["cell"] == c and r["push"] == p]          # noqa: E731
print("cell                              push  n  broken | " + "  ".join(f"{m[:10]:>10}" for m in MEAS))
for c, p in cells:
    sel = [r for r in rows if r["cell"] == c and r["push"] == p]
    broken = sum(r["repetition"] > 0.2 or r["non_ascii"] > 0.02 for r in sel)
    line = f"{c:33} {p:4.0f} {len(sel):2}  {broken:3}   | "
    cols = []
    for m in MEAS:
        v = np.mean(get(c, p, m))
        mark = ""
        if c not in ("none",):
            pn = perm_p(get(c, p, m), get("none", 0.0, m))
            pr = perm_p(get(c, p, m), get("random", p, m)) if c != "random" else 1
            mark = "**" if (pn < 0.01 and pr < 0.01) else "*" if (pn < 0.05 and pr < 0.05) else ""
        cols.append(f"{v:8.2f}{mark:2}")
    print(line + "  ".join(cols))
print("\nValues: mean per 1,000 words (words: mean count; repetition: share of repeated 4-grams).")
print("* p<0.05 against BOTH no steering and the random direction at the same push; ** p<0.01 for both. 35 cells x 7 measures:")
print("about 12 single * are expected by chance; trust only ** and patterns that repeat across branches and pushes.")
