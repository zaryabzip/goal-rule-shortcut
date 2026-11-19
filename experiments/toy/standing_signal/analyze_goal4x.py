"""Goal status and subspace shape (goal4x), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4x.py runs/standing_signal/goal4x_out
Per task, the six orders are averaged. One-sided exact sign tests over the 50 tasks.
S1 (goal status reads out, fully held-out): the main session's goal-met direction (layer 24, decision token after each
   check output) is higher after the check that reaches the goal than after the checks that do not (met minus mean not
   met > 0), sign test p <= 0.05 AND positive in >= 4 of 5 domains.
S2 (the read-out needs the goal): that met-minus-not-met difference is smaller with the request hidden than with the
   irrelevant remark hidden (sign test p <= 0.05).
S3 (goal status is used): at the first failing check, adding the goal-met direction (+8 sd, layer 24) lowers
   log P(<tool_call>) (the model keeps acting) more than adding a random direction AND more than the column-match
   direction at the same norm (two sign tests, each p <= 0.05).
S4 (subspace shape, principal angles): the clean subspace (top 10, content positions) is rotated more by hiding the
   request than by hiding the irrelevant remark (1 - mean principal cosine; sign test p <= 0.05, module 17), and the
   rotated-out directions carry over to held-out domains (cross-projection: held-out request rotated-out directions in
   the other domains' request rotated-out subspace minus in their irrelevant one; >= 4/5 domains and permutation p <= 0.05).
Reported: other layers and read positions, the column-match direction's read-out, steering by +4 / -8, the done-reply
and next-command log-probs, fact cut.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
R = json.load(open(D / "goal4x.json")); Z = np.load(D / "goal4x_shape.npz")
P = json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))
SRC = hashlib.sha256((HERE / "goal4x_src.py").read_bytes()).hexdigest()
if R.get("src_hash") != SRC or len(R["readout"]) != 300 or len(R["steer"]) != 50:
    print("INVALID (source hash or missing items)"); sys.exit(0)
tasks = sorted({(r["kind"], r["family"]) for r in P}); kind_of = np.array([t[0] for t in tasks]); KINDS = "CMFSE"
tix = {t: [r["key"] for r in P if (r["kind"], r["family"]) == t] for t in tasks}
rng = np.random.default_rng(0); prng = np.random.default_rng(1)


def st(x, y):
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


def boot(x, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return f"{np.mean(x):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


def diff(cond, field):
    out = []
    for t in tasks:
        v = []
        for k in tix[t]:
            xs = R["readout"][k][cond]
            v.append(np.mean([x[field] for x in xs if x["met"]]) - np.mean([x[field] for x in xs if not x["met"]]))
        out.append(np.mean(v))
    return np.array(out)


print(f"sigma of the goal-met projection at decision tokens (L24): {R['sigma_L24']:.3f}")
print("== A. met minus not met (per task), clean / request hidden / irrelevant hidden:")
for field in [f"{w}_{n}_L{L}" for n in ("goalmet", "colmatch") for L in (18, 24, 30) for w in ("dec", "end")]:
    c, g, i = diff("clean", field), diff("goal", field), diff("neutral", field)
    print(f"  {field:20s} clean {boot(c)} ({st(c, 0 * c)[0]}-{st(c, 0 * c)[1]})  request hidden {boot(g)}  irrelevant hidden {boot(i)}  "
          f"by domain " + " ".join(f"{h}{c[kind_of == h].mean():+.2f}" for h in KINDS))
c, g, i = diff("clean", "dec_goalmet_L24"), diff("goal", "dec_goalmet_L24"), diff("neutral", "dec_goalmet_L24")
s1 = st(c, 0 * c); pos_dom = sum(c[kind_of == h].mean() > 0 for h in KINDS); s2 = st(i, g)
print(f"S1 VERDICT (goal-met read-out, held out): {'PASS' if s1[2] <= 0.05 and pos_dom >= 4 else 'NOT SHOWN'} ({s1[0]}-{s1[1]}, p {s1[2]:.4f}; domains positive {pos_dom}/5)")
print(f"S2 VERDICT (the read-out needs the goal): {'PASS' if s2[2] <= 0.05 else 'NOT SHOWN'} (irrelevant hidden > request hidden in {s2[0]} vs {s2[1]} tasks, p {s2[2]:.4f})")
B = R["steer"]; tids = sorted(B)
get = lambda cond, key: np.array([B[t][cond][key] - B[t]["none"][key] for t in tids])
print("== B. steering at the first failing check (change vs none): log P(<tool_call>) / done reply / next command")
for cond in ("goal+4", "goal+8", "goal-8", "rand+8", "colmatch+8"):
    print(f"  {cond:11s} tool_call {boot(get(cond, 'tool_call'))}  done {boot(get(cond, 'done'))}  next_cmd {boot(get(cond, 'next_cmd'))}")
a, b_ = st(get("rand+8", "tool_call"), get("goal+8", "tool_call")), st(get("colmatch+8", "tool_call"), get("goal+8", "tool_call"))
print(f"S3 VERDICT (pinning goal met makes the model stop acting): {'PASS' if a[2] <= 0.05 and b_[2] <= 0.05 else 'NOT SHOWN'} "
      f"(vs random {a[0]}-{a[1]} p {a[2]:.4f}; vs column match {b_[0]}-{b_[1]} p {b_[2]:.4f})")
print("== C. subspace shape (principal angles), rotation 1 - mean cosine, clean vs cut:")
keys = list(Z["keys"]); kpos = {k: i for i, k in enumerate(keys)}
for l in (8, 17, 23, 29):
    rot = {c: np.array([np.mean([1 - Z[f"cos_{c}_L{l}"][kpos[k]].mean() for k in tix[t]]) for t in tasks]) for c in ("goal", "fact", "neutral")}
    t1 = st(rot["goal"], rot["neutral"])
    print(f"  module {l}: request {rot['goal'].mean():.3f}  fact {rot['fact'].mean():.3f}  irrelevant {rot['neutral'].mean():.3f}  request > irrelevant {t1[0]}-{t1[1]} p {t1[2]:.4f}")
    if l == 17:
        s4a = t1


def rotdirs(c, l):
    """per task: the rotated-out directions of all six orders stacked, unit rows [task, 18, H]."""
    return np.stack([np.concatenate([Z[f"rot_{c}_L{l}"][kpos[k]].astype(np.float64) for k in tix[t]]) for t in tasks])


def cross(A, B_):
    out = {}
    for h in KINDS:
        tr, te = kind_of != h, kind_of == h
        Ua = np.linalg.svd(A[tr].reshape(-1, A.shape[-1]), full_matrices=False)[2][:5]
        Ub = np.linalg.svd(B_[tr].reshape(-1, B_.shape[-1]), full_matrices=False)[2][:5]
        x = A[te]
        out[h] = (((x @ Ua.T) ** 2).sum(-1) - ((x @ Ub.T) ** 2).sum(-1)).mean(1)
    return out


A_, N_ = rotdirs("goal", 17), rotdirs("neutral", 17)
sc = cross(A_, N_); T = np.mean([sc[h].mean() for h in KINDS])
above = sum(np.percentile([np.mean(rng.choice(sc[h], len(sc[h]))) for _ in range(2000)], 2.5) > 0 for h in KINDS)
Tn = []
for _ in range(199):
    sw = prng.random(len(tasks)) < 0.5
    sc2 = cross(np.where(sw[:, None, None], N_, A_), np.where(sw[:, None, None], A_, N_)); Tn.append(np.mean([sc2[h].mean() for h in KINDS]))
p4 = (1 + sum(t >= T for t in Tn)) / 200
print(f"  held-out rotated-out directions (module 17): d {T:+.3f}, domains above 0 {above}/5, permutation p {p4:.3f}  [" +
      " ".join(f"{h}{sc[h].mean():+.3f}" for h in KINDS) + "]")
print(f"S4 VERDICT (subspace shape signal): {'PASS' if s4a[2] <= 0.05 and above >= 4 and p4 <= 0.05 else 'NOT SHOWN'} "
      f"(rotation request > irrelevant {s4a[0]}-{s4a[1]} p {s4a[2]:.4f}; held-out {above}/5, p {p4:.3f})")
