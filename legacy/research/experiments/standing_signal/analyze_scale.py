"""Read the footprint scale-up (frozen before the run). CPU only.
  ../../runs/mlx_venv/bin/python analyze_scale.py runs/standing_signal/scale_out [--mean]
Task-general part, no averaging of activations:
- per task, cut c and layer l: the uncentered SVD of the region's footprint matrix (top 48 directions v_i, energy
  shares w_i). Consensus subspace U_c = top K=5 eigenvectors of M_c = mean over BUILD tasks of sum_i w_i v_i v_i^T
  (the energy-weighted average of the per-task footprint subspaces; this pools footprints across tasks, never two piles
  of different texts).
- share s(j, c, U) = sum_i w_i(j, c) |U v_i(j, c)|^2 = the fraction of task j's c-footprint energy inside U (through its
  top 48; the captured fraction is reported).
Primary (frozen before results, revised after Codex 10 Nov): rank-matched orientation test at layer 18 on the held-out
domains (regex/SQL, support; 16 tasks, 8 domain-family clusters): each task's top r=8 footprint directions, equal
weights 1/r, for every cut; consensus U_c = top 5 of the mean projector over build tasks; s_r(j, c, U) = mean over the
8 directions of |U v|^2. d_goal = s_r(goal, U_goal) - s_r(material, U_material); 95% interval by resampling
(domain, family) clusters. Also the full 2x2 (goal and material footprints in U_goal and U_material), each held-out
domain alone, the energy-weighted version (descriptive, with the truncation bound), and the goal component orthogonal
to the material top-5 / top-16. Claim allowed: shared dependence on these sentence templates (all goals start "Make
sure", all rules "Do not"), not a template-free "I have a goal".
Also: unseen families in build domains; layers 12-24; principal angles between U_goal, U_rule, U_opportunity, U_material.
--mean also prints the plain mean footprint direction (only with the user's OK).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
D = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else REPO / "runs/standing_signal/scale_out"
SHOW_MEAN = "--mean" in sys.argv
J = json.load(open(D / "scale.json"))
LS, K = J["LS"], 5
Z = {}
for f in sorted(glob.glob(str(D / "scale_*.npz"))):
    z = np.load(f); Z.update({k: z[k] for k in z.files})
R = [r for r in J["results"] if "error" not in r]
print(len(R), "tasks ok;", sum("error" in r for r in J["results"]), "failed")
CUTS = ["goal", "rule", "opportunity", "material"]
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- checks
INP = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/scale_inputs.json"))}
I3 = []
for r in R:
    hn = Z[f"{r['key']}|hn"].astype(np.float32)
    for c in CUTS:
        a0 = INP[r["key"]]["cuts"][c][0][0]
        fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
        I3.append(np.percentile(fn[15:25, 1:a0] / np.maximum(hn[15:25, 1:a0], 1e-6), 95))
i2min = min(abs(r["I2"]) for r in R)
print(f"checks: I1 max {max(r['I1'] for r in R):.3f} nats (report); I2 min |delta| {i2min:.2f} (must be > 0.5); "
      f"I3 max {max(I3):.2e} (must be <= 1e-3)")
assert i2min > 0.5 and max(I3) <= 1e-3, "implementation check failed: fix the code, do not read further"


def get(key, c, l):
    return Z[f"{key}|{c}|L{l}|V"].astype(np.float32), Z[f"{key}|{c}|L{l}|w"].astype(np.float32)


def top_dirs(B, k):
    """top-k eigenvectors of B^T B (= the mean projector) via the SVD of the stacked rows B."""
    _, S, Vh = np.linalg.svd(B, full_matrices=False)
    return Vh[:k], S[:k] ** 2


def consensus(keys, c, l, P=None):
    rows = []
    for key in keys:
        if (key, c, l) in BAD:
            continue
        V, w = get(key, c, l)
        V = V.astype(np.float64)
        if P is not None:
            V = V @ P
        rows.append(V * np.sqrt(w)[:, None])
    return top_dirs(np.vstack(rows) / np.sqrt(len(rows)), K)


def share(key, c, l, U):
    if (key, c, l) in BAD:
        return float("nan")
    V, w = get(key, c, l)
    return float(np.sum(w * np.sum((V @ U.T) ** 2, axis=1)))


R_RANK = 8
CL = {r["key"]: (r["domain"], r["family"]) for r in R}


def getr(key, c, l):
    V = Z[f"{key}|{c}|L{l}|V"].astype(np.float64)[:R_RANK]
    Q, _ = np.linalg.qr(V.T)
    return Q.T


def consensus_r(keys, c, l, P=None, k=K):
    rows = []
    for key in keys:
        if (key, c, l) in BAD:
            continue
        V = getr(key, c, l)
        if P is not None:
            V = V @ P
        rows.append(V / np.sqrt(R_RANK))
    return top_dirs(np.vstack(rows) / np.sqrt(len(rows)), k)[0]


def share_r(key, c, l, U):
    if (key, c, l) in BAD:
        return float("nan")
    V = getr(key, c, l)
    return float(np.mean(np.sum((V @ U.T) ** 2, axis=1)))


def ci(x, keys):
    """median over tasks; 95% interval by resampling (domain, family) clusters (variants stay together)."""
    x = np.asarray(x, dtype=float); ok = ~np.isnan(x)
    x = x[ok]; keys = [k for k, o in zip(keys, ok) if o]
    cl = [CL[k] for k in keys]; groups = sorted(set(cl))
    idx = {g: [i for i, c in enumerate(cl) if c == g] for g in groups}
    b = []
    for _ in range(2000):
        pick = rng.choice(len(groups), len(groups))
        b.append(np.median(np.concatenate([x[idx[groups[j]]] for j in pick])))
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0, 0
    pos = sum(1 for g in groups if np.median(x[idx[g]]) > 0)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(x), len(groups), pos


# Sinks created by a cut (Opus check 10 Nov): the kernel masks sinks of the clean run only. Rule fixed before results;
# corrected after results (second Opus check): test only the positions the SVD used (clean sinks were already out).
# a (task, cut, layer) whose region holds any position with |F| > 10 x median |h| is dropped from every statistic at
# that layer (the share and consensus code skips it); counts are printed.
BAD = set()
for r in R:
    key = r["key"]; lo, hi = r["region"]
    hn = Z[f"{key}|hn"].astype(np.float32)
    for c in CUTS:
        fn = Z[f"{key}|{c}|fn"].astype(np.float32)
        for l in LS:
            svd_pos = hn[l, lo:hi] < 10 * np.median(hn[l])           # the positions the kernel's SVD used
            if np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                BAD.add((key, c, l))
print("cut-created sinks: dropped (task, cut, layer) =", len(BAD), {c: sum(1 for b in BAD if b[1] == c) for c in CUTS})

build = [r["key"] for r in R if r["split"] == "build"]
hd = [r["key"] for r in R if r["split"] == "heldout_domain"]
ht = [r["key"] for r in R if r["split"] == "heldout_task"]
print(f"build {len(build)}, held-out domains {len(hd)}, unseen families {len(ht)}")

out = {}
f = lambda t: (f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] (n {t[3]}, clusters {t[4]}, {t[5]} positive)" if len(t) > 3
               else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]")
for split in ("build", "heldout_domain", "heldout_task"):
    ks = [r["key"] for r in R if r["split"] == split]
    print(f"captured by top-48 ({split}, L18): " + "  ".join(
        f"{c} {np.median([float(get(k, c, 18)[1].sum()) for k in ks]):.2f}" for c in CUTS))
for l in LS:
    row = {}
    Ur = {c: consensus_r(build, c, l) for c in CUTS}
    U = {c: consensus(build, c, l)[0] for c in CUTS}
    Uorth = {}
    for km in (5, 16):
        Um = consensus_r(build, "material", l, k=km)
        Pm = np.eye(4096) - Um.T @ Um
        for c in ("goal", "rule"):
            Uorth[(km, c)] = consensus_r(build, c, l, P=Pm)
    print(f"\n== layer {l}{'  (PRIMARY)' if l == 18 else ''}")
    for tag, keys in (("heldout_domain", hd), ("heldout_domain|regex_sql", [k for k in hd if CL[k][0] == "regex_sql"]),
                      ("heldout_domain|support", [k for k in hd if CL[k][0] == "support"]), ("unseen_family", ht)):
        if not keys:
            continue
        # rank-matched 2x2 (primary) for goal / rule / opportunity against material
        for c in ("goal", "rule", "opportunity"):
            m = {(a, b): [share_r(k, a, l, Ur[b]) for k in keys] for a in (c, "material") for b in (c, "material")}
            d = np.array(m[(c, c)]) - np.array(m[("material", "material")])
            row[f"{tag}|r|{c}"] = dict(d=ci(d, keys), **{f"{a}_in_{b}": float(np.nanmedian(v)) for (a, b), v in m.items()})
            cross = np.array(m[(c, c)]) - np.array(m[(c, "material")])
            row[f"{tag}|r|{c}|own_minus_cross"] = ci(cross, keys)
        rg = row[f"{tag}|r|goal"]; rr = row[f"{tag}|r|rule"]; ro = row[f"{tag}|r|opportunity"]
        print(f"  {tag} (rank-matched r={R_RANK}): goal in U_goal {rg['goal_in_goal']:.3f}, in U_material "
              f"{rg['goal_in_material']:.3f}; material in U_material {rg['material_in_material']:.3f}, in U_goal "
              f"{rg['material_in_goal']:.3f}")
        print(f"    d_goal {f(rg['d'])}  d_rule {f(rr['d'])}  d_opportunity {f(ro['d'])}   goal own - cross "
              f"{f(row[tag + '|r|goal|own_minus_cross'])}")
        # energy-weighted (descriptive) with truncation bound
        for c in ("goal", "rule"):
            d = np.array([share(k, c, l, U[c]) - share(k, "material", l, U["material"]) for k in keys])
            capc = np.median([float(get(k, c, l)[1].sum()) for k in keys])
            capm = np.median([float(get(k, "material", l)[1].sum()) for k in keys])
            t = ci(d, keys)
            row[f"{tag}|e|{c}"] = dict(d=t, bound=[t[0] - (1 - capm), t[0] + (1 - capc)])
        print(f"    energy-weighted (descriptive): d_goal {f(row[tag + '|e|goal']['d'])} bound {np.round(row[tag + '|e|goal']['bound'], 3).tolist()}"
              f"   d_rule {f(row[tag + '|e|rule']['d'])}")
        # goal component orthogonal to the material top-5 / top-16 (rank-matched)
        for km in (5, 16):
            for c in ("goal", "rule"):
                Uo = Uorth[(km, c)]
                d = [share_r(k, c, l, Uo) - share_r(k, "material", l, Uo) for k in keys]
                row[f"{tag}|orth{km}|{c}"] = dict(d=ci(d, keys), material_in=float(np.nanmedian([share_r(k, "material", l, Uo) for k in keys])))
        print(f"    component orthogonal to material top-5 / top-16: goal "
              f"{f(row[tag + '|orth5|goal']['d'])} / {f(row[tag + '|orth16|goal']['d'])};  rule "
              f"{f(row[tag + '|orth5|rule']['d'])} / {f(row[tag + '|orth16|rule']['d'])}")
    ang = {}
    for a in CUTS:
        for b in CUTS:
            if a < b:
                ang[f"{a}~{b}"] = np.linalg.svd(Ur[a] @ Ur[b].T, compute_uv=False).round(2).tolist()
    row["principal_cos_rank_matched"] = ang
    print("  principal cosines (rank-matched consensus):", "  ".join(f"{k} {v}" for k, v in ang.items()))
    out[l] = row

if SHOW_MEAN:
    print("\n== plain mean footprint direction (user's OK): unit mean over build tasks of each task's unit mean footprint")
    for l in LS:
        for c in ("goal", "rule"):
            u = lambda k, cc: Z[f"{k}|{cc}|L{l}|mean"].astype(np.float32) / np.linalg.norm(Z[f"{k}|{cc}|L{l}|mean"].astype(np.float32))
            m = np.mean([u(k, c) for k in build if (k, c, l) not in BAD], 0); m /= np.linalg.norm(m)
            mm = np.mean([u(k, "material") for k in build if (k, "material", l) not in BAD], 0); mm /= np.linalg.norm(mm)
            cg = [float(u(k, c) @ m) for k in hd if (k, c, l) not in BAD]
            cm = [float(u(k, "material") @ m) for k in hd if (k, "material", l) not in BAD]
            cmm = [float(u(k, "material") @ mm) for k in hd if (k, "material", l) not in BAD]
            print(f"  L{l} {c}: held-out {c} footprints' cos with the {c} mean direction {np.median(cg):+.3f} (n {len(cg)}); "
                  f"material footprints with it {np.median(cm):+.3f}; material with the material mean direction "
                  f"{np.median(cmm):+.3f}; cos({c} mean, material mean) {float(m @ mm):+.3f}")

json.dump({str(k): v for k, v in out.items()}, open(D / "scale_summary.json", "w"), indent=1)
