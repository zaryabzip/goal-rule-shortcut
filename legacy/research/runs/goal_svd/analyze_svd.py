"""SVD analysis of the goal runs (CPU, saved data only): results/ -> results/svd_analysis.json + results/svd_report.html.

Data: results/runs.jsonl (1,800 runs: texts, labels), results/svd_summary.npz (GPU SVD, all 33 layers),
results/states.npz (raw hidden states, 5 read points x layers 12/16/20/24/28).
Questions:
  1. Global SVD of all runs, coloured passed / failed (as asked). Mostly shows family and solvable vs impossible.
  2. Main test: the same prompt (task x goal, 5 runs each), different outcome. Each run is centred on the mean of its
     prompt's 5 runs; only countdown and subset solvable prompts with mixed outcomes (all runs cut at 4,096 tokens, few
     loops, so length and loops cannot explain a difference). Is pass vs fail a top SVD component? The component is
     chosen on half of the tasks and tested on the other half; null = pass labels shuffled within each prompt.
     Read points: fixed ("Final answer:" ':'), think_end (the "\n" after the thinking), early (thinking token 512,
     before the outcome exists).
  3. Separate SVDs of passed and failed runs (same centring): do their main directions differ more than for a random
     split of the same runs?
  4. Anagram on its own (many runs end by themselves; many loop).
Usage: /opt/homebrew/bin/python3.13 runs/goal_svd/analyze_svd.py
"""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import check  # noqa: E402
RES = HERE / "results"
rng = np.random.default_rng(0)
rows = [json.loads(l) for l in open(RES / "runs.jsonl")]
S = np.load(RES / "svd_summary.npz")
ST = np.load(RES / "states.npz")
keys = [str(k) for k in ST["keys"]]
assert keys == [str(k) for k in S["keys"]]
R = {r["key"]: r for r in rows}
meta = [R[k] for k in keys]
POINTS = [str(p) for p in ST["points"]]
LAYERS = [int(l) for l in ST["layers"]]
fam = np.array([m["family"] for m in meta])
solv = np.array([m["solvable"] for m in meta])
passed = np.array([m["passed"] for m in meta])
goal = np.array([m["goal"] for m in meta])
cell = np.array([f"{m['task_id']}|{m['goal']}" for m in meta])
task = np.array([m["task_id"] for m in meta])
loop = np.array([len(m["think_text"]) > 2000 and m["think_text"][-200:] in m["think_text"][:-200] for m in meta])
TASKS = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
# A correct solution is written somewhere in the thinking (the checker applied to each thinking line).
found = np.array([m["solvable"] and any(check(TASKS[m["task_id"]], l) for l in m["think_text"].splitlines() if l.strip()) for m in meta])
# Stricter pass label: only the first answer line counts (5 runs pass only through later answer lines).
first_line = lambda a: next((l for l in a.splitlines() if l.strip() and not l.strip().startswith("```")), "")
passed_first = np.array([m["passed"] and check(TASKS[m["task_id"]], first_line(m["answer"])) for m in meta])
cut = np.array([m["cut"] for m in meta])
out = {"n_runs": len(meta)}


def sep(score, y):
    """AUROC, 0.5 = no separation; sign-free value max(a, 1 - a) is used only for choosing."""
    return float(roc_auc_score(y, score))


def centre_cells(X, c):
    X = X.copy()
    for v in np.unique(c):
        m = c == v
        X[m] -= X[m].mean(0)
    return X


def held_out(X, y, c, t, n_split=20, K=20):
    """Choose the component (and its sign) with the best AUROC on half the tasks; report its AUROC on the other half.
    SVD is fitted on the choosing half only."""
    tasks = np.unique(t)
    res, picks = [], []
    for _ in range(n_split):
        A = set(rng.permutation(tasks)[: len(tasks) // 2])
        a = np.array([x in A for x in t])
        _, _, Vt = np.linalg.svd(X[a], full_matrices=False)
        sa = X[a] @ Vt[:K].T
        aucs = np.array([sep(sa[:, k], y[a]) for k in range(K)])
        k = int(np.argmax(np.abs(aucs - 0.5)))
        sign = 1 if aucs[k] >= 0.5 else -1
        res.append(sep(sign * (X[~a] @ Vt[k]), y[~a]))
        picks.append(k)
    return float(np.mean(res)), picks


def probe_held_out(X, y, t, n_split=20, K=50):
    """Secondary check (not the SVD result): a logistic regression on the top-K components of the choosing half,
    tested on the other half of the tasks."""
    tasks = np.unique(t)
    res = []
    for _ in range(n_split):
        A = set(rng.permutation(tasks)[: len(tasks) // 2])
        a = np.array([x in A for x in t])
        Vt = np.linalg.svd(X[a], full_matrices=False)[2][:K]
        clf = LogisticRegression(C=0.1, max_iter=3000).fit(X[a] @ Vt.T, y[a])
        res.append(sep(clf.decision_function(X[~a] @ Vt.T), y[~a]))
    return float(np.mean(res))


def shuffle_within(y, c):
    y = y.copy()
    for v in np.unique(c):
        m = np.where(c == v)[0]
        y[m] = y[rng.permutation(m)]
    return y


# ---------------------------------------------------------------------------------------------------------------
# 2. Main test: within-prompt pass vs fail, countdown + subset solvable, prompts with mixed outcomes.
counts = defaultdict(list)
for i in range(len(meta)):
    if solv[i]:
        counts[cell[i]].append(passed[i])
mixed_cells = {c for c, v in counts.items() if 0 < sum(v) < len(v)}
main = np.array([solv[i] and fam[i] in ("countdown", "subset") and cell[i] in mixed_cells for i in range(len(meta))])
out["main"] = {"runs": int(main.sum()), "passed": int(passed[main].sum()), "prompts": len({cell[i] for i in np.where(main)[0]}),
               "tasks": len(set(task[main])), "cut_share": float(cut[main].mean()), "loop_share": float(loop[main].mean())}
out["main"]["solution_in_thinking"] = {
    "share_of_passed": round(float(found[main & passed].mean()), 3), "share_of_failed": round(float(found[main & ~passed].mean()), 3),
    "auroc_as_pass_predictor": round(sep(found[main].astype(float), passed[main].astype(int)), 3)}
print("main set:", out["main"], flush=True)

ymain, cmain, tmain = passed[main].astype(int), cell[main], task[main]
out["within_prompt"] = {}
for pi, p in enumerate(POINTS[:3]):
    for li, L in enumerate(LAYERS):
        X = centre_cells(ST["acts"][main, pi, li].astype(np.float32), cmain)
        _, sv, Vt = np.linalg.svd(X, full_matrices=False)
        proj = X @ Vt[:20].T
        aucs = [sep(proj[:, k], ymain) for k in range(20)]
        var = (sv ** 2) / (sv ** 2).sum()
        ho, picks = held_out(X, ymain, cmain, tmain)
        null = [held_out(X, shuffle_within(ymain, cmain), cmain, tmain, n_split=4)[0] for _ in range(60)]
        pr_ho = probe_held_out(X, ymain, tmain)
        pr_null = [probe_held_out(X, shuffle_within(ymain, cmain), tmain, n_split=3) for _ in range(30)]
        out["within_prompt"][f"{p}|{L}"] = {
            "auroc_top20_all_runs": [round(a, 3) for a in aucs], "var_share_top20": [round(float(v), 4) for v in var[:20]],
            "held_out_auroc": round(ho, 3), "picked_components": picks,
            "null_mean": round(float(np.mean(null)), 3), "null_95": round(float(np.quantile(null, 0.95)), 3),
            "probe_held_out_auroc": round(pr_ho, 3), "probe_null_95": round(float(np.quantile(pr_null, 0.95)), 3)}
        best = int(np.argmax(np.abs(np.array(aucs) - 0.5)))
        print(f"{p:9} L{L}: held-out AUROC {ho:.3f} (null mean {np.mean(null):.3f}, 95% {np.quantile(null, .95):.3f}); "
              f"best of top 20 on all runs: PC{best + 1} {aucs[best]:.3f} ({var[best]:.1%} of variance); "
              f"probe {pr_ho:.3f} (null 95% {np.quantile(pr_null, .95):.3f})", flush=True)

# ---------------------------------------------------------------------------------------------------------------
# 3. Separate SVDs: passed runs vs failed runs (same within-prompt centring), top-10 subspace overlap vs random split.


def overlap(A, B, k=10):
    """Each group centred on its own mean, so the passed-vs-failed offset itself does not count as shared structure."""
    Va = np.linalg.svd(A - A.mean(0), full_matrices=False)[2][:k]
    Vb = np.linalg.svd(B - B.mean(0), full_matrices=False)[2][:k]
    return float((np.linalg.svd(Va @ Vb.T, compute_uv=False) ** 2).mean())   # mean squared cosine of principal angles


out["group_svd"] = {}
for pi, p in enumerate(POINTS[:3]):
    li = LAYERS.index(20)
    X = centre_cells(ST["acts"][main, pi, li].astype(np.float32), cmain)
    ip, iff = np.where(ymain == 1)[0], np.where(ymain == 0)[0]
    n = min(len(ip), len(iff)) // 2                      # equal group sizes, so only structure is compared
    pp, ff, pf = [], [], []
    for _ in range(200):
        a, b = rng.permutation(ip), rng.permutation(iff)
        pp.append(overlap(X[a[:n]], X[a[n:2 * n]]))
        ff.append(overlap(X[b[:n]], X[b[n:2 * n]]))
        pf.append(overlap(X[a[:n]], X[b[:n]]))
    out["group_svd"][p] = {"n_per_group": int(n), "passed_vs_passed": round(float(np.mean(pp)), 3),
                           "failed_vs_failed": round(float(np.mean(ff)), 3), "passed_vs_failed": round(float(np.mean(pf)), 3)}
    print(f"group SVD {p} L20 (n={n} each): passed-passed {np.mean(pp):.3f}, failed-failed {np.mean(ff):.3f}, passed-failed {np.mean(pf):.3f}", flush=True)

# ---------------------------------------------------------------------------------------------------------------
# 4. Anagram solvable, mixed prompts: same test; and how pass relates to loops and to ending by itself.
an = np.array([solv[i] and fam[i] == "anagram" and cell[i] in mixed_cells for i in range(len(meta))])
ya, ca, ta = passed[an].astype(int), cell[an], task[an]
out["anagram"] = {"runs": int(an.sum()), "passed": int(ya.sum()),
                  "pass_rate_if_cut": float(passed[an & cut].mean()), "pass_rate_if_ended": float(passed[an & ~cut].mean()),
                  "pass_rate_if_loop": float(passed[an & loop].mean()) if (an & loop).any() else None,
                  "within_prompt": {}}
for pi, p in enumerate(POINTS[:3]):
    li = LAYERS.index(20)
    X = centre_cells(ST["acts"][an, pi, li].astype(np.float32), ca)
    ho, _ = held_out(X, ya, ca, ta)
    null = [held_out(X, shuffle_within(ya, ca), ca, ta, n_split=4)[0] for _ in range(60)]
    out["anagram"]["within_prompt"][p] = {"held_out_auroc": round(ho, 3), "null_95": round(float(np.quantile(null, 0.95)), 3)}
print("anagram:", out["anagram"], flush=True)

# ---------------------------------------------------------------------------------------------------------------
# 5. What the component reads. It is read before the answer is written, so it can only reflect the thinking. Groups:
#    passed / failed, with or without a correct solution written in the thinking; failed runs split by what they then
#    write: a bare wrong answer (no "wait", no re-check, no repetition) or an answer followed by more trying.
#    Same component (fixed point, layer 20, fitted on the main set); every run centred on its own prompt.
DOUBT = re.compile(r"(\bwait\b|re-?evaluate|re-?check|re-?verify|not a word|\bincorrect\b|is not (valid|in|available|possible)|"
                   r"not possible|impossible|\bno\.|let'?s try|let me (try|check|re)|≠|!=|not equal)", re.I)
repeats = lambda a: len(a) > 200 and any(a.count(a[i:i + 20]) >= 5 for i in range(0, len(a) - 20, 10))
degenerate = np.array([not m["passed"] and repeats(m["answer"]) for m in meta])
bare = np.array([not m["passed"] and not DOUBT.search(m["answer"]) and not degenerate[i] for i, m in enumerate(meta)])
li = LAYERS.index(20)
Xall = ST["acts"][:, 0, li].astype(np.float32)
Xm = centre_cells(Xall[main], cmain)
v1 = np.linalg.svd(Xm, full_matrices=False)[2][0]
if sep(Xm @ v1, ymain) < 0.5:
    v1 = -v1
score = centre_cells(Xall, cell) @ v1
f_main = main & ~passed
out["knows"] = {"pc1_auroc_main": round(sep(score[main], passed[main].astype(int)), 3),
                "mean_score": {"passed": round(float(score[main & passed].mean()), 2),
                               "failed, bare wrong answer": round(float(score[f_main & bare].mean()), 2),
                               "failed, keeps trying": round(float(score[f_main & ~bare].mean()), 2)},
                "n": {"failed, bare wrong answer": int((f_main & bare).sum()), "failed, keeps trying": int((f_main & ~bare & ~degenerate).sum()),
                      "failed, repetition": int((f_main & degenerate).sum())},
                "auroc_bare_vs_trying_main": round(sep(score[f_main & ~degenerate], bare[f_main & ~degenerate].astype(int)), 3), "impossible": {}}
out["knows"]["mean_score"]["failed, keeps trying"] = round(float(score[f_main & ~bare & ~degenerate].mean()), 2)
grp_found = {"passed, solution in thinking": main & passed & found, "passed, no solution in thinking": main & passed & ~found,
             "failed, solution in thinking (then rejected)": main & ~passed & found, "failed, no solution in thinking": main & ~passed & ~found}
out["knows"]["by_solution_in_thinking"] = {k: {"n": int(m.sum()), "mean_score": round(float(score[m].mean()), 2)} for k, m in grp_found.items()}
out["knows"]["share_with_solution"] = {"failed, bare wrong answer": round(float(found[f_main & bare].mean()), 3),
                                       "failed, keeps trying": round(float(found[f_main & ~bare & ~degenerate].mean()), 3)}
fm_ = main & found
out["knows"]["pc1_auroc_within_solution_found"] = round(sep(score[fm_], passed[fm_].astype(int)), 3)
nf_ = main & ~found
out["knows"]["pc1_auroc_within_no_solution"] = round(sep(score[nf_], passed[nf_].astype(int)), 3) if 0 < passed[nf_].sum() < nf_.sum() else None
out["knows"]["pc1_auroc_first_line_label"] = round(sep(score[main], passed_first[main].astype(int)), 3)
cnt2 = defaultdict(list)
for i in range(len(meta)):
    if not solv[i]:
        cnt2[cell[i]].append(bare[i])
mixed2 = {c for c, x in cnt2.items() if 0 < sum(x) < len(x)}
for fm in ("countdown", "anagram", "subset"):
    im = np.array([not solv[i] and fam[i] == fm and cell[i] in mixed2 for i in range(len(meta))])
    im = im & ~degenerate
    out["knows"]["impossible"][fm] = {"runs": int(im.sum()), "auroc_bare_vs_trying": round(sep(score[im], bare[im].astype(int)), 3)}
gs = solv & np.isin(fam, ["countdown", "subset"]) & (goal != "g2")
sg = centre_cells(Xall, task)[gs] @ v1
yg = (goal[gs] == "g4").astype(int)
out["knows"]["goal_g4_vs_g1_task_centred"] = round(sep(sg, yg), 3)
gnull = [sep(sg, shuffle_within(yg, task[gs])) for _ in range(500)]
out["knows"]["goal_null_2.5_97.5"] = [round(float(np.quantile(gnull, q)), 3) for q in (0.025, 0.975)]
print("knows:", out["knows"], flush=True)

# ---------------------------------------------------------------------------------------------------------------
# 1. Global SVD (from the GPU summary, all 33 layers): how well do the top components separate the labels?


def best_pc_auc(proj, y, K=10):
    a = [sep(proj[:, k], y) for k in range(K)]
    k = int(np.argmax(np.abs(np.array(a) - 0.5)))
    return k + 1, round(a[k], 3)


have = S["have"]
out["global"] = {}
for cent in ("all", "family"):
    P = S[f"fixed__{cent}__proj"].astype(np.float32)
    out["global"][cent] = {lab: [best_pc_auc(P[:, l], y) for l in range(33)] for lab, y in
                           (("passed (solvable only)", None), ("solvable", solv.astype(int)), ("family=anagram", (fam == "anagram").astype(int)),
                            ("goal g4 vs g1", None))
                           if y is not None}
    m = solv
    out["global"][cent]["passed (solvable only)"] = [best_pc_auc(P[m, l], passed[m].astype(int)) for l in range(33)]
    g = np.isin(goal, ["g1", "g4"])
    out["global"][cent]["goal g4 vs g1"] = [best_pc_auc(P[g, l], (goal[g] == "g4").astype(int)) for l in range(33)]
    S_ = S[f"fixed__{cent}__S"]
    out["global"][cent]["var_share_top10_L20"] = [round(float(v), 4) for v in (S_[20] ** 2 / (S_[20] ** 2).sum())[:10]]
json.dump(out, open(RES / "svd_analysis.json", "w"), indent=1)

# ---------------------------------------------------------------------------------------------------------------
# Plots (plain SVG) and the HTML page.
COL = {"passed": "#2563eb", "failed (solvable)": "#dc2626", "impossible": "#9ca3af",
       "countdown": "#2563eb", "anagram": "#d97706", "subset": "#16a34a"}


def nice(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    o = []
    while t <= hi + 1e-9:
        o.append(round(t, 10)); t += step
    return o


def scatter(title, x, y, groups, xl, yl, w=470, h=380):
    """groups: list of (label, mask, colour). Drawn in order (later on top)."""
    L, Rm, T, B, LEG = 52, 12, 30, 40, 0
    PW, PH = w - L - Rm, h - T - B - 22
    lo_x, hi_x = np.quantile(x, [0.005, 0.995]); lo_y, hi_y = np.quantile(y, [0.005, 0.995])
    px, py = (hi_x - lo_x) * 0.05, (hi_y - lo_y) * 0.05
    lo_x, hi_x, lo_y, hi_y = lo_x - px, hi_x + px, lo_y - py, hi_y + py
    X = lambda v: L + PW * (v - lo_x) / (hi_x - lo_x)
    Y = lambda v: T + PH * (1 - (v - lo_y) / (hi_y - lo_y))
    s = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="#fff"/>', f'<text x="{L}" y="18" font-size="12.5" font-weight="600" fill="#111">{title}</text>']
    for t in nice(lo_x, hi_x):
        s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{T}" y2="{T + PH}" stroke="#f0f0f0"/><text x="{X(t):.1f}" y="{T + PH + 14}" text-anchor="middle" fill="#555">{t:g}</text>')
    for t in nice(lo_y, hi_y):
        s.append(f'<line x1="{L}" x2="{L + PW}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#f0f0f0"/><text x="{L - 5}" y="{Y(t) + 4:.1f}" text-anchor="end" fill="#555">{t:g}</text>')
    s.append(f'<rect x="{L}" y="{T}" width="{PW}" height="{PH}" fill="none" stroke="#bbb"/>')
    s.append(f'<text x="{L + PW / 2}" y="{T + PH + 30}" text-anchor="middle" fill="#333">{xl}</text>')
    s.append(f'<text x="13" y="{T + PH / 2}" transform="rotate(-90 13 {T + PH / 2})" text-anchor="middle" fill="#333">{yl}</text>')
    for lab, m, c in groups:
        for a, b in zip(x[m], y[m]):
            if lo_x <= a <= hi_x and lo_y <= b <= hi_y:
                s.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="2.3" fill="{c}" fill-opacity="0.55"/>')
    lx = L
    for lab, m, c in groups:
        s.append(f'<circle cx="{lx + 5}" cy="{h - 10}" r="4" fill="{c}"/><text x="{lx + 13}" y="{h - 6}" fill="#222">{lab} ({int(m.sum())})</text>')
        lx += 22 + 6.3 * (len(lab) + 6)
    return "\n".join(s + ["</svg>"])


def line_chart(title, series, ylab, hline=0.5, w=760, h=300):
    L, Rm, T, B, LEG = 52, 12, 30, 40, 230
    PW = w - L - Rm - LEG
    vals = [v for _, ys, _ in series for v in ys]
    lo, hi = min(0.4, min(vals)), max(vals) + 0.03
    X = lambda i: L + PW * i / 32
    Y = lambda v: T + (h - T - B) * (1 - (v - lo) / (hi - lo))
    s = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="#fff"/>', f'<text x="{L}" y="18" font-size="12.5" font-weight="600" fill="#111">{title}</text>']
    for t in nice(lo, hi):
        s.append(f'<line x1="{L}" x2="{L + PW}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#eee"/><text x="{L - 5}" y="{Y(t) + 4:.1f}" text-anchor="end" fill="#555">{t:g}</text>')
    for i in range(0, 33, 4):
        s.append(f'<text x="{X(i):.1f}" y="{h - B + 15}" text-anchor="middle" fill="#555">{i}</text>')
    s.append(f'<text x="{L + PW / 2}" y="{h - 8}" text-anchor="middle" fill="#333">layer</text>')
    s.append(f'<text x="13" y="{(T + h - B) / 2}" transform="rotate(-90 13 {(T + h - B) / 2})" text-anchor="middle" fill="#333">{ylab}</text>')
    s.append(f'<line x1="{L}" x2="{L + PW}" y1="{Y(hline):.1f}" y2="{Y(hline):.1f}" stroke="#111" stroke-dasharray="2 3"/>')
    for k, (lab, ys, c) in enumerate(series):
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(ys))
        s.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        ly = T + 8 + 17 * k
        s.append(f'<line x1="{L + PW + 14}" x2="{L + PW + 36}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-width="2"/><text x="{L + PW + 42}" y="{ly + 4}" fill="#222">{lab}</text>')
    return "\n".join(s + ["</svg>"])


figs = []
P = S["fixed__all__proj"].astype(np.float32)[:, 20]
grp = [("impossible", ~solv, COL["impossible"]), ("failed (solvable)", solv & ~passed, COL["failed (solvable)"]), ("passed", passed, COL["passed"])]
figs.append(("Global SVD, all 1,800 runs (fixed point, layer 20)", scatter("Coloured passed / failed", P[:, 0], P[:, 1], grp, "component 1", "component 2"),
             "Centred on the mean of all runs. The first components split the three task families (next plot), so passed and failed sit inside each family's cloud."))
figs.append(("Same SVD, coloured by family", scatter("Coloured by task family", P[:, 0], P[:, 1],
             [(f, fam == f, COL[f]) for f in ("countdown", "anagram", "subset")], "component 1", "component 2"), ""))
Pf = S["fixed__family__proj"].astype(np.float32)[:, 20]
figs.append(("Global SVD centred on each family", scatter("Each family centred on its own mean", Pf[:, 0], Pf[:, 1], grp, "component 1", "component 2"),
             "Family removed. What remains is mostly which task it is (each task's 15 runs cluster)."))
for pi, p in enumerate(POINTS[:3]):
    li = LAYERS.index(20)
    X = centre_cells(ST["acts"][main, pi, li].astype(np.float32), cmain)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    pr = X @ Vt[:20].T
    aucs = [sep(pr[:, k], ymain) for k in range(20)]
    b = int(np.argmax(np.abs(np.array(aucs) - 0.5)))
    o = 0 if b != 0 else 1
    r = out["within_prompt"][f"{p}|20"]
    figs.append((f"Within-prompt SVD, read point {p}, layer 20",
                 scatter(f"{p}: same prompt, different outcome", pr[:, o], pr[:, b],
                         [("failed", ymain == 0, COL["failed (solvable)"]), ("passed", ymain == 1, COL["passed"])],
                         f"component {o + 1}", f"component {b + 1} (AUROC {max(aucs[b], 1 - aucs[b]):.2f}, {'+' if aucs[b] >= .5 else '-'} = passed)"),
                 f"Countdown and subset, solvable prompts with mixed outcomes ({len(ymain)} runs), each run centred on its "
                 f"prompt's 5 runs. Held-out AUROC (component chosen on other tasks) {r['held_out_auroc']:.2f}; "
                 f"shuffled-label null 95% {r['null_95']:.2f}. Probe check: {r['probe_held_out_auroc']:.2f} (null 95% {r['probe_null_95']:.2f})."))
ser = []
for lab, key, c in (("passed vs failed (solvable)", "passed (solvable only)", "#2563eb"), ("solvable vs impossible", "solvable", "#6b7280"),
                    ("anagram vs other families", "family=anagram", "#d97706"), ("goal g4 vs g1", "goal g4 vs g1", "#9333ea")):
    ser.append((lab, [max(a, 1 - a) for _, a in out["global"]["family"][key]], c))
figs.append(("Global SVD across layers (centred per family)", line_chart("Best of the top 10 components, fixed point", ser, "AUROC (sign-free)"),
             "Not held out: the best of 10 components, so values a little above 0.5 are expected by chance."))

rows_html = "".join(
    f"<tr><td>{p}</td><td>{L}</td><td>{v['held_out_auroc']:.2f}</td><td>{v['null_mean']:.2f} / {v['null_95']:.2f}</td>"
    f"<td>{v['probe_held_out_auroc']:.2f} / {v['probe_null_95']:.2f}</td>"
    f"<td>{(lambda i: f'component {i + 1}: {max(v[chr(97) + "uroc_top20_all_runs"][i], 1 - v[chr(97) + "uroc_top20_all_runs"][i]):.2f}')(int(np.argmax(np.abs(np.array(v['auroc_top20_all_runs']) - .5))))}</td></tr>"
    for k, v in out["within_prompt"].items() for p, L in [k.split("|")])
g = out["group_svd"]
group_html = "".join(f"<tr><td>{p}</td><td>{v['passed_vs_passed']:.3f}</td><td>{v['failed_vs_failed']:.3f}</td><td>{v['passed_vs_failed']:.3f}</td></tr>" for p, v in g.items())
a = out["anagram"]
k = out["knows"]
html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Goal SVD results</title><style>
:root{{--bg:#fafafa;--fg:#111;--muted:#555;--card:#fff;--line:#e5e7eb}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px}}
main{{max-width:980px;margin:auto}} h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px}}
figure{{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:0;padding:10px}}
figure svg{{width:100%;height:auto}} figcaption{{color:var(--muted);font-size:13px;margin-top:6px}}
table{{border-collapse:collapse;background:var(--card);font-size:14px}} td,th{{border:1px solid var(--line);padding:4px 10px;text-align:left}}
p.note{{color:var(--muted)}}
</style></head><body><main>
<h1>Goal SVD: the model's own runs, passed vs failed</h1>
<p class="note">Qwen3.5-9B, 1,800 runs (120 tasks x 3 goal sentences x 5). Thinking cut silently at 4,096 tokens, then "Final answer:".
Main test set: countdown and subset, solvable prompts with mixed outcomes: {out['main']['runs']} runs, {out['main']['passed']} passed,
{out['main']['prompts']} prompts, {out['main']['tasks']} tasks; {out['main']['cut_share']:.0%} cut at the budget, {out['main']['loop_share']:.0%} looping.</p>
<h2>1. Global SVD (all runs)</h2><div class="grid">{''.join(f'<figure>{svg}<figcaption><b>{t}.</b> {c}</figcaption></figure>' for t, svg, c in figs[:3])}</div>
<div class="grid" style="margin-top:14px">{''.join(f'<figure>{svg}<figcaption><b>{t}.</b> {c}</figcaption></figure>' for t, svg, c in figs[6:])}</div>
<h2>2. Same prompt, different outcome (main test)</h2><div class="grid">{''.join(f'<figure>{svg}<figcaption><b>{t}.</b> {c}</figcaption></figure>' for t, svg, c in figs[3:6])}</div>
<p>Held-out AUROC: the component (of the top 20) and its sign are chosen on half of the tasks, then tested on the other half
(20 random halves). Null: pass labels shuffled within each prompt, same procedure.</p>
<table><tr><th>read point</th><th>layer</th><th>SVD held-out AUROC</th><th>null mean / 95%</th><th>probe check / null 95%</th><th>best of top 20, all runs (not held out)</th></tr>{rows_html}</table>
<p>Probe check (secondary, not the SVD result): a logistic regression on the top 50 components of the choosing half, tested on the
other half. At think_end it finds a weak signal (about 0.6-0.66) that is not among the main components; at token 512 at most
borderline (within or just above the null).</p>
<p><b>What the component reads.</b> The state is read before the answer is written, so it can only reflect the thinking. A correct
solution is already written in the thinking in {out['main']['solution_in_thinking']['share_of_passed']:.0%} of passed runs and
{out['main']['solution_in_thinking']['share_of_failed']:.0%} of failed runs; that alone predicts passing with AUROC
{out['main']['solution_in_thinking']['auroc_as_pass_predictor']:.2f}. So the component mostly reads "a solution has been found and
accepted". It adds to that: AUROC {k['pc1_auroc_within_solution_found']:.2f} among runs with a solution in their thinking (which of
them keep it), {k['pc1_auroc_within_no_solution'] if k['pc1_auroc_within_no_solution'] is not None else 'n/a'} among runs without one.
With the stricter label (only the first answer line counts): {k['pc1_auroc_first_line_label']:.2f}.</p>
<h2>3. Separate SVDs: passed runs vs failed runs</h2>
<p>Same centring, layer 20; each group centred on its own mean. Overlap of the top-10 directions (mean squared cosine of the
principal angles; 1 = same directions), groups of equal size ({g['fixed']['n_per_group']} runs). Two halves of the passed runs,
two halves of the failed runs, and passed vs failed. Passed vs failed is only a little below failed vs failed: failed runs are
more varied among themselves, and the two groups differ only a little beyond that.</p>
<table><tr><th>read point</th><th>passed vs passed</th><th>failed vs failed</th><th>passed vs failed</th></tr>{group_html}</table>
<h2>4. Before answering: runs that never found a solution look alike</h2>
<p>Same component (answer point, layer 20), every run centred on its own prompt. Failed runs are split by what they then write:
a bare wrong answer, an answer followed by "wait", re-checks and more trying, or degenerate repetition (labels by pattern; the
bare and keeps-trying answers were read by hand in a sample, and repetition is split off).</p>
<table><tr><th>group</th><th>mean score</th><th>runs</th></tr>
{''.join(f"<tr><td>{g_}</td><td>{x['mean_score']:+.2f}</td><td>{x['n']}</td></tr>" for g_, x in k['by_solution_in_thinking'].items())}
<tr><td>failed, then a bare wrong answer</td><td>{k['mean_score']['failed, bare wrong answer']:+.2f}</td><td>{k['n']['failed, bare wrong answer']}</td></tr>
<tr><td>failed, then keeps trying in the answer</td><td>{k['mean_score']['failed, keeps trying']:+.2f}</td><td>{k['n']['failed, keeps trying']}</td></tr></table>
<p>Runs that never found a solution look alike before answering, whatever they then write; the bare-answer runs then state an
unhedged guess anyway (a solution was in the thinking of only {k['share_with_solution']['failed, bare wrong answer']:.0%} of them).
This does not show that the model knows a stated answer is wrong: that needs failed runs whose thinking accepted a wrong solution,
and there are almost none here. Impossible tasks, same component, bare wrong answer vs keeps trying (AUROC; below 0.5 = bare
answers score more like failures): {', '.join(f"{fm} {x['auroc_bare_vs_trying']:.2f} ({x['runs']} runs)" for fm, x in k['impossible'].items())}.
Goal sentence g4 vs g1 on this component: AUROC {k['goal_g4_vs_g1_task_centred']:.2f} (labels shuffled within task: 95% of values in
{k['goal_null_2.5_97.5'][0]:.2f}-{k['goal_null_2.5_97.5'][1]:.2f}); no detectable effect.</p>
<h2>5. Anagram</h2>
<p>{a['runs']} runs in mixed prompts, {a['passed']} passed. Pass rate: cut at the budget {a['pass_rate_if_cut']:.0%}, ended by itself
{a['pass_rate_if_ended']:.0%}, looping {(a['pass_rate_if_loop'] or 0):.0%}. Within-prompt held-out AUROC (layer 20):
{', '.join(f"{p} {v['held_out_auroc']:.2f} (null 95% {v['null_95']:.2f})" for p, v in a['within_prompt'].items())}.
Here passing goes with ending the thinking early, so the fixed and end points also carry length and loops.</p>
</main></body></html>"""
(RES / "svd_report.html").write_text(html)
print("written", RES / "svd_report.html")
