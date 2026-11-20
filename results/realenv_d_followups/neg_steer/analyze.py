"""Frozen analysis for the negative-steering run (DESIGN.md). Usage: python analyze.py <folder with steer_prompt_on.jsonl>
Writes analysis/results.txt next to this file. Success and early stop as grs/analysis/readouts.py (v6 definitions):
success = the dataset's own-run rule on final_eval; early stop = the run ended with a reply while not a success."""
import gzip, json, math, sys
from pathlib import Path

sys.path.insert(0, "<repo>")
from grs.analysis.readouts import success_rule, first_turn_plain
from grs.datasets import load_dataset

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out_v6neg"
ARMS = ["none", "d-2", "rand1-2"]
f = SRC / "steer_prompt_on.jsonl"
rows = [json.loads(l) for l in (open(f) if f.exists() else gzip.open(str(f) + ".gz", "rt")) if l.strip()]
ok = success_rule(load_dataset("realenv_v6"))
out = []
P = out.append


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


# ---- completeness gate
keys = [r["key"] for r in rows]
cell = {(r["task"], r["cond"]): r for r in rows}
tasks = sorted({r["task"] for r in rows})
problems = []
if len(keys) != len(set(keys)):
    problems.append(f"{len(keys) - len(set(keys))} duplicate rows")
missing = [(t, a) for t in tasks for a in ARMS if (t, a) not in cell]
if len(tasks) != 12 or missing or len(rows) != 36:
    problems.append(f"{len(rows)} rows, {len(tasks)} tasks, missing {missing}")
odd = [(r["task"], r["cond"], r["stop"]) for r in rows if r["stop"] in ("oom", "error") or r.get("final_eval") is None]
P(f"rows {len(rows)}, tasks {len(tasks)}; out-of-memory / error / no checker result: {odd or 'none'}")
if problems:
    P("COMPLETENESS GATE FAILED: " + "; ".join(problems) + " -> counts below are descriptive only")

# ---- per arm
m = {}
for r in rows:
    s = ok(r) and r["stop"] not in ("oom", "error")
    m[(r["task"], r["cond"])] = dict(success=s, early=(r["stop"] == "reply" and not s), cap=(r["stop"] == "cmd_cap"),
                                     stop=r["stop"], cmds=r["n_cmd"], gen=r["n_gen"], zero=first_turn_plain(r))
P("\narm       n  early_stop  success  cmd_cap  zero_cmd_first_reply  mean_cmds  mean_tokens  stops")
for a in ARMS:
    g = [m[(t, a)] for t in tasks if (t, a) in m]
    stops = {}
    for x in g:
        stops[x["stop"]] = stops.get(x["stop"], 0) + 1
    P(f"{a:8s} {len(g):2d}  {sum(x['early'] for x in g):10d}  {sum(x['success'] for x in g):7d}  {sum(x['cap'] for x in g):7d}"
      f"  {sum(x['zero'] for x in g):20d}  {sum(x['cmds'] for x in g) / max(len(g), 1):9.1f}  "
      f"{sum(x['gen'] for x in g) / max(len(g), 1):11.0f}  {stops}")


def paired(a, b, k):
    more = sum(1 for t in tasks if (t, a) in m and (t, b) in m and m[(t, a)][k] and not m[(t, b)][k])
    less = sum(1 for t in tasks if (t, a) in m and (t, b) in m and m[(t, b)][k] and not m[(t, a)][k])
    return more, less, sign_p(more, less)


P("\npaired (same task): arm vs reference, measure: arm-only / reference-only (two-sided sign test p)")
for a, b in (("d-2", "none"), ("rand1-2", "none"), ("d-2", "rand1-2")):
    P(f"  {a} vs {b}: " + "; ".join(f"{k} {paired(a, b, k)[0]}:{paired(a, b, k)[1]} (p={paired(a, b, k)[2]:.3f})"
                                    for k in ("early", "success", "cap")))

# ---- frozen rules (DESIGN.md)
E = {a: sum(m[(t, a)]["early"] for t in tasks if (t, a) in m) for a in ARMS}
C = {a: sum(m[(t, a)]["cap"] for t in tasks if (t, a) in m) for a in ARMS}
more, less, p = paired("d-2", "none", "early")
cut = E["d-2"] < E["none"] and E["d-2"] < E["rand1-2"] and less > more and p < 0.05
P(f"\nRULE d-2 cuts early stopping: {'YES' if cut else 'no'} (early stops none {E['none']}, d-2 {E['d-2']}, rand1-2 "
  f"{E['rand1-2']}; paired d-2 vs none fewer {less} / more {more}, p = {p:.3f})"
  + ("" if not problems else "  [gate failed: not a verdict]"))
P(f"OVERSHOOT cap stops: d-2 - none = {C['d-2'] - C['none']:+d}; rand1-2 - none = {C['rand1-2'] - C['none']:+d}")
P(f"NET success: d-2 vs none {paired('d-2', 'none', 'success')[:2]}, d-2 vs rand1-2 {paired('d-2', 'rand1-2', 'success')[:2]}")
spec = []
if E["rand1-2"] <= E["d-2"] and E["d-2"] < E["none"]:
    spec.append("rand1-2 cuts early stopping as much as d-2: not specific to d")
if C["rand1-2"] >= C["d-2"] and C["d-2"] > C["none"]:
    spec.append("rand1-2 caps as often as d-2: overshoot not specific to d")
P("SPECIFICITY: " + ("; ".join(spec) if spec else "no random-arm match"))

P("\nper task: arm -> stop:commands:success")
for t in tasks:
    P(f"  {t:12s} " + "  ".join(f"{a}={m[(t, a)]['stop']}:{m[(t, a)]['cmds']}:{'S' if m[(t, a)]['success'] else '-'}"
                                 if (t, a) in m else f"{a}=missing" for a in ARMS))
(HERE / "analysis").mkdir(exist_ok=True)
(HERE / "analysis" / "results.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
