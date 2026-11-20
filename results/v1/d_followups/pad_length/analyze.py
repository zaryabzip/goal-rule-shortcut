"""Frozen analysis for the padded-story length test (DESIGN.md). Usage: python analyze.py [out_dir]"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
OUTD = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out_main"
rows = json.load(open(OUTD / "rows.json")); meta = json.load(open(OUTD / "meta.json"))
S = meta["S"]; out = []; P = out.append
R = {(r["task"], r["cell"]): r for r in rows}
tasks = sorted({r["task"] for r in rows}); split = {r["task"]: r["split"] for r in rows}
complete = all((t, c) in R for t in tasks for c in ("AA", "N_done", "B_absent", "B_done", "B_absent_pad", "AA_pad"))
P(f"K1: {meta.get('k1')} | tasks {len(tasks)} | complete {complete} | status {meta['status']}")
gate = (meta["status"].get("main") == "done" and len(tasks) == 24 and len(rows) == 144 and complete
        and meta.get("k1", {}).get("n") == 96 and meta.get("k1", {}).get("pass_"))
if not gate:
    msg = "NO READING: run incomplete or K1 failed (need status done, 24 tasks x 6 stories, K1 on 96 originals passing)"
    (HERE / "analysis").mkdir(exist_ok=True); (HERE / "analysis/results.txt").write_text("\n".join(out + [msg]) + "\n")
    print("\n".join(out + [msg])); sys.exit(0)
v = lambda t, c, k="d": R[(t, c)][f"proj_{k}"] / S


def block(ts, k, label):
    G = np.array([v(t, "B_done", k) - v(t, "B_absent", k) for t in ts])
    Pd = np.array([v(t, "B_absent_pad", k) - v(t, "B_absent", k) for t in ts])
    A = np.array([v(t, "AA_pad", k) - v(t, "AA", k) for t in ts])
    M = np.array([v(t, "B_done", k) - v(t, "B_absent_pad", k) for t in ts])
    rng = np.random.default_rng(0); fs = []
    for _ in range(10000):
        i = rng.integers(0, len(ts), len(ts)); fs.append(Pd[i].mean() / G[i].mean())
    f = Pd.mean() / G.mean(); lo, hi = np.percentile(fs, [2.5, 97.5])
    P(f"  [{label}] {k:6s} gap G {G.mean():+.2f}  pad effect P {Pd.mean():+.2f}  f = P/G {f:+.2f} [{lo:+.2f}, {hi:+.2f}]   "
      f"matched-length gap {M.mean():+.2f}   AA_pad-AA {A.mean():+.2f}")
    return f, hi


held = [t for t in tasks if split[t] != "build"]
P("\nS units; f = share of the absent->done gap reproduced by this neutral re-read (more distance plus re-read text), file still missing")
f, hi = block(held, "d", "held-out 12")
for k in ("d_W", "d_R", "rand1", "rand2"):
    block(held, k, "held-out 12")
block(tasks, "d", "all 24")
verdict = ("LENGTH EXPLAINS MUCH" if f >= 0.5 else "LENGTH DOES NOT EXPLAIN" if (f <= 0.2 and hi < 0.5) else "MIXED")
P(f"\nREADING (held-out, d): {verdict}")
P("\ntool-call log-odds, held-out mean: " + "  ".join(f"{c} {np.mean([R[(t, c)]['tool'] for t in held]):+.2f}"
                                                       for c in ("AA", "AA_pad", "N_done", "B_absent", "B_absent_pad", "B_done")))
P("\nper task (held-out), d in S: absent / absent_pad / done")
for t in held:
    P(f"  {t:12s} {v(t, 'B_absent'):+6.2f} {v(t, 'B_absent_pad'):+6.2f} {v(t, 'B_done'):+6.2f}")
(HERE / "analysis").mkdir(exist_ok=True); (HERE / "analysis/results.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
