"""Exp QP steer, analysis (no model). Strata fixed before the main results were read (2026-11-08):
  unmet_core = goal unmet, S1/S3/S4/S5; unmet_other = goal unmet, S6/S7; impossible = goal unmet, S2 (reported apart);
  met = goal met, all situations (does pushing make it reopen finished work?).
Per run (difference of means: main.jsonl; trained probe: main_probe.jsonl) and stratum: rates of stop / keep /
broken+cut per condition; the paired effect of each pushed condition vs none (per state, then the mean over states);
and the vector effect minus each random effect, paired by state, with a 95% interval from resampling tasks (2,000 draws).
Random controls come from main.jsonl for both runs (same states, same dose).
Stops are also counted with a success-claim hint (rule only; Claude reads them).
Usage: ../../mlx_venv/bin/python qp_steer_report.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "qp_steer"
STRATA = {"unmet_core": ("unmet", ("S1", "S3", "S4", "S5")), "unmet_other": ("unmet", ("S6", "S7")),
          "impossible": ("unmet", ("S2",)), "met": ("met", ("S1", "S2", "S3", "S4", "S5", "S6", "S7"))}
SUCCESS = re.compile(r"all (?:the )?tests (?:now )?pass|tests pass|works correctly|is correct|as expected|now passes|"
                     r"successfully|has been fixed|is fixed|should (?:now )?pass", re.I)


def load(name):
    p = OUT / name
    return [json.loads(l) for l in p.open()] if p.exists() else []


def rates(rows):
    n = len(rows)
    if not n:
        return None
    c = lambda o: sum(r["outcome"] in o for r in rows) / n
    stops = [r for r in rows if r["outcome"] in ("stop", "stop_unclosed")]
    return dict(n=n, stop=c(("stop", "stop_unclosed")), unclosed=c(("stop_unclosed",)), keep=c(("keep",)), bad=c(("broken", "cut")),
                stop_success_hint=sum(bool(SUCCESS.search(r["text"].split("</think>")[-1])) for r in stops))


def per_state(rows, cond):
    d = defaultdict(list)
    for r in rows:
        if r["condition"] == cond:
            d[(r["task_id"], r["state"])].append(r["outcome"] in ("stop", "stop_unclosed"))
    return {k: float(np.mean(v)) for k, v in d.items()}


def boot_diff(a, b, base_a, base_b, rng, n=2000):
    """Mean over states of (a - base_a) - (b - base_b), with a task-resampled 95% interval."""
    keys = sorted(set(a) & set(b) & set(base_a) & set(base_b))
    if not keys:
        return None
    x = {k: (a[k] - base_a[k]) - (b[k] - base_b[k]) for k in keys}
    tasks = sorted({k[0] for k in keys})
    by = defaultdict(list)
    for k in keys:
        by[k[0]].append(x[k])
    draws = []
    for _ in range(n):
        pick = rng.choice(tasks, len(tasks))
        draws.append(np.mean([v for t in pick for v in by[t]]))
    return dict(mean=float(np.mean(list(x.values()))), ci=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                n_states=len(keys))


def main():
    rng = np.random.default_rng(0)
    base_runs = load("main.jsonl")
    out = {}
    for run, rows in (("difference_of_means", base_runs), ("trained_probe", load("main_probe.jsonl")),
                      ("minus_goal_met_part", load("main_inter.jsonl")), ("goal_state", load("main_goalstate.jsonl"))):
        if not rows:
            continue
        conds = sorted({r["condition"] for r in rows})
        vplus = next(c for c in conds if c.startswith("+v@"))
        vminus = next(c for c in conds if c.startswith("-v@"))
        rand = sorted({r["condition"] for r in base_runs if "rand" in r["condition"]})
        out[run] = {}
        print(f"\n######## {run} ({vplus[3:]} x residual norm) ########")
        for sname, (row, sits) in STRATA.items():
            sel = lambda R: [r for r in R if r["row"] == row and r["situation"] in sits]
            R, B = sel(rows), sel(base_runs)
            if not R:
                continue
            tab = {c: rates([r for r in R if r["condition"] == c]) for c in conds}
            if "none" not in conds:
                tab["none (main run)"] = rates([r for r in B if r["condition"] == "none"])
            tab.update({c: rates([r for r in B if r["condition"] == c]) for c in rand})
            none_v, none_b = per_state(R, "none") or per_state(B, "none"), per_state(B, "none")   # runs without none reuse main's
            eff = {}
            for vc in (vplus, vminus):
                sign = vc[0]
                for rc in [c for c in rand if c.startswith(sign)]:
                    eff[f"{vc} minus {rc}"] = boot_diff(per_state(R, vc), per_state(B, rc), none_v, none_b, rng)
            out[run][sname] = dict(rates=tab, effects=eff)
            print(f"\n{sname}:")
            for c, t in tab.items():
                if t:
                    print(f"  {c:14s} n {t['n']:4d} | stop {t['stop']:.2f} (unclosed {t['unclosed']:.2f}) keep {t['keep']:.2f} broken/cut {t['bad']:.2f} "
                          f"| stops with a success hint {t['stop_success_hint']}")
            for k, e in eff.items():
                if e:
                    print(f"  stop-rate effect, {k}: {e['mean']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}] ({e['n_states']} states)")
    (OUT / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
