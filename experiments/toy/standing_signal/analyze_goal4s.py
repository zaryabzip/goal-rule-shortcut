"""Goal v4 search (all layers, neurons, principal angles, necessity), frozen before the run. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4s.py runs/standing_signal/goal4s_out
Component: goal PRESENCE (request visible vs hidden). Agreed criteria: held-out domains vs a matched unrelated control,
own behaviour, ablation vs random and unrelated controls; the needed fact is a comparison, not a veto.
1. Held-out signal per layer (residual): cross-projection d = |U_R f|^2 - |U_N f|^2 for each held-out request footprint
   (U fit on the other four domains); domains with a bootstrap interval above 0, and a per-task request/irrelevant swap
   permutation (499). Layers with >= 4/5 and p <= 0.05 are marked (a profile, not one verdict; caveat: d also rises when
   the irrelevant footprints are just noisier).
   Neurons: the 64 neurons picked on the four training domains, scored on the held-out domain: mean signed z of the
   request footprint (rising neurons +, falling neurons -) vs the same neurons' irrelevant-remark footprint.
2. Principal angles per layer: per domain, the top 5 directions of its 10 request footprints; mean cosine of the
   principal angles between the domains' subspaces (10 pairs), the same for the irrelevant remark and the fact, and the
   request vs fact and request vs irrelevant subspaces (all 50 tasks), at all 36 layers. Random 5-dim subspaces of a
   4096-dim space: expected mean cosine about 0.03.
3. Can the model do without it (teacher-forced log-prob of the agent's own commands; replies reported too):
   N1 (verdict): with all 36 layers' U_R removed the commands become less likely than with U_N removed AND than with the
     same amount removed along a random direction (paired over 50 tasks, one-sided exact sign tests, each p <= 0.05).
     Share of the request-cut damage reproduced: sum(all_req - clean) / sum(req_mask - clean).
   N2 (verdict): the 64 selected neurons set to their no-request level lower the commands more than 64 random neurons
     (same layers) (one-sided sign test p <= 0.05).
   Per-layer profile: L_req vs L_irr and vs L_size, paired mean differences with intervals, sign tests; layers that pass
     both after Holm correction over 36 layers are marked.
4. Creative views (14 Nov; characterization unless marked):
   a. layer groups: footprints unit-normalized per layer and concatenated over early (first third), middle, late layers
      and over all layers; the same held-out cross-projection;
   b. decision tokens: the footprint at the token before each <tool_call> and before the final reply, per layer, same
      cross-projection, next to the content-average result;
   c. where along the run: relative footprint by position bin and by token class, request vs fact vs irrelevant;
   d. attention: request vs irrelevant (length-matched) attention mass per layer and head, from content positions and
      from decision tokens; the heads picked on four domains; H1 (verdict): hiding the request from only those 8 heads
      lowers the agent's commands more than hiding it from 8 random heads in the same layers (one-sided sign test
      p <= 0.05);
   e. logit lens of the mean request footprint and the first shared direction;
   f. subspace structure: principal-angle spectrum (10 angles) across domains per layer group; subspace tracking across
      layers (U_R at layer l vs l+3);
   g. goal-only subspace (request footprints with the fact and irrelevant subspaces projected out, fit on four domains):
      held-out share of the request footprint vs the fact and irrelevant footprints in it;
   h. tokens: goal-dependent tokens = agent command / reply tokens whose log-prob drops >= 0.5 when the request is hidden
      but changes < 0.1 when the fact or the irrelevant remark is hidden; fact-dependent tokens the same the other way.
      D1 (verdict, double dissociation): removing the goal-only subspace (all layers) lowers goal-dependent tokens more
      than fact-dependent tokens, AND removing the fact-only subspace lowers fact-dependent tokens more than
      goal-dependent tokens (per task, one-sided sign tests, each p <= 0.05; tasks with both token sets). Also N1 and the
      layer groups re-scored on goal-dependent tokens only.
INVALID if the inputs do not match or any of the 50 items is missing.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]); REPO = HERE.parents[1]
M2 = len(sys.argv) > 2 and sys.argv[2] == "model2"                     # second model (Qwen2.5-7B-Instruct): goal4s2 files
P = json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))
if M2:
    IN_HASH = hashlib.sha256(json.dumps(json.load(open(REPO / "runs/standing_signal/sae4_msgs.json")), sort_keys=True).encode()).hexdigest()
else:
    IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                          for r in P]).encode()).hexdigest()
SRC_HASH = hashlib.sha256((HERE / ("goal4s2_src.py" if M2 else "goal4s_src.py")).read_bytes()).hexdigest()
KINDS = "CMFSE"
R = json.load(open(D / ("goal4s2.json" if M2 else "goal4s.json"))); Z = np.load(D / ("goal4s2_foot.npz" if M2 else "goal4s_foot.npz"))
NL = int(Z["res_clean"].shape[1])
print("model:", "Qwen2.5-7B-Instruct (second model)" if M2 else "Qwen3-8B", "| layers", NL)
B_ = json.load(open(REPO / "runs/standing_signal/goal4_beh.json")); ORD = {b["tid"]: b["order"] for b in B_}
SEL = sorted(r["key"] for r in P if r["order"] == ORD[r["family"]])
NEED = ["clean", "req_mask", "irr_mask", "fact_mask", "all_req", "all_irr", "all_size", "neu_sel", "neu_rand", "heads_sel",
        "heads_rand", "all_gonly", "all_fonly"] + [f"grp{g}_{k}" for g in range(3) for k in ("req", "gonly", "fonly")] + \
       [f"L{l}_{k}" for l in range(NL) for k in ("req", "irr", "size")]
bad = [k for k in SEL if k not in R.get("items", {}) or any(c not in R["items"][k] or not all(np.isfinite([R["items"][k][c]["cmd"], R["items"][k][c]["reply"]])) for c in NEED)]
arrs = ["res_clean", "neu_clean", "prof_bins", "prof_cls"] + [f"{a}_foot_{c}" for a in ("res", "neu", "dec") for c in ("goal", "fact", "neutral")]
if R.get("in_hash") != IN_HASH or R.get("src_hash") != SRC_HASH or str(Z["in_hash"]) != IN_HASH or bad or sorted(R["items"]) != SEL \
        or any(a not in Z.files or not np.isfinite(Z[a]).all() for a in arrs):
    print(f"INVALID (hash, items, conditions or arrays; {len(bad)} items incomplete or non-finite)"); sys.exit(0)
tasks = [tuple(t.split("|")) for t in Z["tasks"]]; kind_of = np.array([t[0] for t in tasks])
RES = {"clean": Z["res_clean"].astype(np.float64)}; NEU = {"clean": Z["neu_clean"].astype(np.float64)}
FR = {c: Z[f"res_foot_{c}"].astype(np.float64) for c in ("goal", "fact", "neutral")}
FN = {c: Z[f"neu_foot_{c}"].astype(np.float64) for c in ("goal", "fact", "neutral")}
rng = np.random.default_rng(0); prng = np.random.default_rng(1)


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def top5(X):
    return np.linalg.svd(X, full_matrices=False)[2][:5]


def boot(x, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cross(fa, fb):
    out = {}
    for h in KINDS:
        tr, te = kind_of != h, kind_of == h
        out[h] = ((fa[te] @ top5(fa[tr]).T) ** 2).sum(1) - ((fa[te] @ top5(fb[tr]).T) ** 2).sum(1)
    return out


def T_of(sc):
    return float(np.mean([sc[h].mean() for h in KINDS]))


def sign_test(x, y):
    """one-sided: x > y more often than y > x (paired floats); exact binomial on the non-ties."""
    n10 = int(np.sum(x > y)); n01 = int(np.sum(x < y)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


# ---------------------------------------------------------------- 1. held-out signal per layer
print("== 1. held-out signal per layer (residual; d, domains above 0, permutation p; marked = >= 4/5 and p <= 0.05)")
prof = []
for l in range(NL):
    fR, fN = unit(FR["goal"][:, l]), unit(FR["neutral"][:, l])
    sc = cross(fR, fN); T = T_of(sc); above = sum(boot(sc[h], 1000)[1] > 0 for h in KINDS)
    Tn = []
    for _ in range(499):
        sw = prng.random(len(tasks)) < 0.5
        Tn.append(T_of(cross(np.where(sw[:, None], fN, fR), np.where(sw[:, None], fR, fN))))
    p = (1 + sum(t >= T for t in Tn)) / 500
    prof.append((l, T, above, p))
    print(f"  L{l:2d}: d {T:+.3f}  {above}/5  p {p:.3f}{'  *' if above >= 4 and p <= 0.05 else ''}   "
          f"norms req {np.median(np.linalg.norm(FR['goal'][:, l], axis=1)):.1f} irr {np.median(np.linalg.norm(FR['neutral'][:, l], axis=1)):.1f}")
print("  neurons picked on four domains, held-out signed z (request footprint vs irrelevant footprint on the same neurons):")
NI = NEU["clean"].shape[2]
for h in KINDS:
    s = R["neurons"][h]["sel"]; sl, sn = np.array(s) // NI, np.array(s) % NI
    sign = np.r_[np.ones(32), -np.ones(32)]
    tr = kind_of != h; scale = np.abs(NEU["clean"][tr]).mean(0) + 1e-3
    te = kind_of == h
    zr = (FN["goal"][te][:, sl, sn] / scale[sl, sn] * sign).mean(1); zn = (FN["neutral"][te][:, sl, sn] / scale[sl, sn] * sign).mean(1)
    print(f"    held out {h}: request {boot(zr)[0]:+.3f} [{boot(zr)[1]:+.3f}, {boot(zr)[2]:+.3f}], irrelevant {zn.mean():+.3f}; "
          f"layers of the picked neurons {np.bincount(sl, minlength=NL).nonzero()[0].tolist()}")

# ---------------------------------------------------------------- 2. principal angles
print("\n== 2. principal angles per layer (mean cosine of the 5 principal angles; random 5-dim subspaces ~0.03)")
for l in range(NL):
    out = []
    for c in ("goal", "neutral", "fact"):
        U = {h: top5(unit(FR[c][kind_of == h, l])) for h in KINDS}
        cs = [np.linalg.svd(U[a] @ U[b].T, compute_uv=False).mean() for i, a in enumerate(KINDS) for b in KINDS[i + 1:]]
        out.append(np.mean(cs))
    Ur, Uf, Un = (top5(unit(FR[c][:, l])) for c in ("goal", "fact", "neutral"))
    rf = np.linalg.svd(Ur @ Uf.T, compute_uv=False).mean(); rn = np.linalg.svd(Ur @ Un.T, compute_uv=False).mean()
    print(f"  L{l:2d}: across domains: request {out[0]:.2f}, irrelevant {out[1]:.2f}, fact {out[2]:.2f} | request vs fact {rf:.2f}, "
          f"request vs irrelevant {rn:.2f}")

# ---------------------------------------------------------------- 3. necessity
keys = sorted(R["items"]); I = R["items"]
for part in ("cmd", "reply"):
    g = lambda c: np.array([I[k][c][part] for k in keys])
    clean = g("clean")
    print(f"\n== 3. can the model do without it? ({'agent commands' if part == 'cmd' else 'final reply'}; mean log-prob change vs clean)")
    print(f"  request cut {boot(g('req_mask') - clean)}; irrelevant cut {boot(g('irr_mask') - clean)}")
    a_r, a_n, a_s = g("all_req"), g("all_irr"), g("all_size")
    t1, t2 = sign_test(a_n, a_r), sign_test(a_s, a_r)
    share = float((a_r - clean).sum() / (g("req_mask") - clean).sum())
    print(f"  all layers: U_R {boot(a_r - clean)}, U_N {boot(a_n - clean)}, same amount random {boot(a_s - clean)}; "
          f"share of the request-cut damage reproduced by U_R {share:+.2f}")
    t3 = sign_test(g("neu_rand"), g("neu_sel"))
    print(f"  neurons: selected {boot(g('neu_sel') - clean)}, random {boot(g('neu_rand') - clean)}; selected lower in {t3[0]} vs {t3[1]} tasks, p {t3[2]:.4f}")
    if part == "cmd":
        n1 = "PASS" if t1[2] <= 0.05 and t2[2] <= 0.05 else "NOT SHOWN"
        n2 = "PASS" if t3[2] <= 0.05 else "NOT SHOWN"
        print(f"  N1 VERDICT (all-layer U_R removal hurts more than unrelated and size-matched random): {n1} "
              f"(vs U_N {t1[0]}-{t1[1]} p {t1[2]:.4f}; vs random {t2[0]}-{t2[1]} p {t2[2]:.4f})")
        print(f"  N2 VERDICT (selected neurons hurt more than random neurons): {n2}")
    print("  per layer (U_R - U_N and U_R - random: paired mean log-prob difference [95% interval]; negative = U_R hurts more; * = both pass Holm over all layers):")
    ps = []
    rows_ = []
    for l in range(NL):
        r_, n_, s_ = g(f"L{l}_req"), g(f"L{l}_irr"), g(f"L{l}_size")
        pa, pb = sign_test(n_, r_)[2], sign_test(s_, r_)[2]
        ps.append(max(pa, pb)); rows_.append((l, boot(r_ - n_, 2000), boot(r_ - s_, 2000), (r_ - clean).mean(), pa, pb))
    order = np.argsort(ps); holm = np.zeros(NL, bool)
    for rank, j in enumerate(order):
        if ps[j] <= 0.05 / (NL - rank):
            holm[j] = True
        else:
            break
    for l, dn, ds, dc, pa, pb in rows_:
        print(f"    L{l:2d}: vs U_N {dn[0]:+.4f} [{dn[1]:+.4f}, {dn[2]:+.4f}] (p {pa:.3f})  vs random {ds[0]:+.4f} [{ds[1]:+.4f}, {ds[2]:+.4f}] "
              f"(p {pb:.3f})  vs clean {dc:+.4f}{'  *' if holm[l] else ''}")


# ---------------------------------------------------------------- 4. creative views
def cross_T(fa, fb):
    return T_of(cross(unit(fa), unit(fb)))


def perm_p(fa, fb, n=199):
    T = cross_T(fa, fb); fa, fb = unit(fa), unit(fb); Tn = []
    for _ in range(n):
        sw = prng.random(len(tasks)) < 0.5
        Tn.append(T_of(cross(np.where(sw[:, None], fb, fa), np.where(sw[:, None], fa, fb))))
    return T, (1 + sum(t >= T for t in Tn)) / (n + 1)


print("\n== 4a. layer groups (unit footprint per layer, concatenated): held-out cross-projection request vs irrelevant")
g3 = np.array_split(np.arange(NL), 3)
for name, idx in (("early", g3[0]), ("middle", g3[1]), ("late", g3[2]), ("all", np.arange(NL))):
    cat = lambda c: np.concatenate([unit(FR[c][:, l]) for l in idx], axis=1)
    T, p = perm_p(cat("goal"), cat("neutral"))
    Tf, pf = perm_p(cat("goal"), cat("fact"))
    print(f"  {name:6s} layers {idx[0]}-{idx[-1]}: d {T:+.3f} (p {p:.3f}); request vs fact d {Tf:+.3f} (p {pf:.3f})")
print("\n== 4b. decision tokens vs the content average (held-out cross-projection request vs irrelevant, d and p)")
DEC = {c: Z[f"dec_foot_{c}"].astype(np.float64) for c in ("goal", "fact", "neutral")}
for l in range(0, NL, 3):
    Td, pd = perm_p(DEC["goal"][:, l], DEC["neutral"][:, l], 99)
    Tc = cross_T(FR["goal"][:, l], FR["neutral"][:, l])
    print(f"  L{l:2d}: decision tokens d {Td:+.3f} (p {pd:.3f}) | content average d {Tc:+.3f}")
print("\n== 4c. where along the run: relative footprint |clean - cut| / |clean| (mean over transcripts)")
PB = Z["prof_bins"].astype(np.float64); PC = Z["prof_cls"].astype(np.float64)        # [transcript, cut, layer, bin/class]
for name, idx in (("early", g3[0]), ("middle", g3[1]), ("late", g3[2])):
    for ci, cn in enumerate(("request", "fact", "irrelevant")):
        prof = PB[:, ci][:, idx].mean((0, 1))
        print(f"  {name:6s} {cn:10s}: bins 1-50 (every 5th) " + " ".join(f"{v:.3f}" for v in prof[::5]) +
              f" | markup {np.nanmean(PC[:, ci][:, idx, 0]):.3f} command {np.nanmean(PC[:, ci][:, idx, 1]):.3f} "
              f"tool {np.nanmean(PC[:, ci][:, idx, 2]):.3f} reply {np.nanmean(PC[:, ci][:, idx, 3]):.3f}")
A = np.load(D / ("goal4s2_att.npz" if M2 else "goal4s_att.npz"))["att"].astype(np.float64)   # [task, layer, rowset, span, head]
print("\n== 4d. attention to the request vs the irrelevant remark (length-matched), mass per token span")
for rs, rn in ((0, "content positions"), (1, "decision tokens")):
    d_ = A[:, :, rs, 0, :] - A[:, :, rs, 2, :]
    per_layer = d_.mean((0, 2))
    print(f"  {rn}: request - irrelevant mass by layer (every 3rd): " + " ".join(f"L{l} {per_layer[l]:+.4f}" for l in range(0, NL, 3)))
    agree = np.stack([np.median(d_[kind_of == h], 0) for h in KINDS])          # [domain, layer, head]
    good = (agree > 0).all(0)
    print(f"    heads with request > irrelevant in all 5 domains: {int(good.sum())} of {good.size}; top 8 by mean: " +
          ", ".join(f"L{l}H{hh} {d_.mean(0)[l, hh]:+.4f}" for l, hh in zip(*np.unravel_index(np.argsort(-np.where(good, d_.mean(0), -1).ravel())[:8], good.shape))))
print("  heads picked on four domains (held-out domain: heads):", {h: R["heads"][h]["sel"] for h in KINDS})
g = lambda c: np.array([I[k][c]["cmd"] for k in keys])
t4 = sign_test(g("heads_rand"), g("heads_sel"))
print(f"  hiding the request from the 8 picked heads: commands {boot(g('heads_sel') - g('clean'))}; 8 random heads "
      f"{boot(g('heads_rand') - g('clean'))}; all heads (request cut) {boot(g('req_mask') - g('clean'))}")
print(f"  H1 VERDICT (picked heads matter more than random heads): {'PASS' if t4[2] <= 0.05 else 'NOT SHOWN'} ({t4[0]}-{t4[1]}, p {t4[2]:.4f}); "
      f"share of the full request-cut damage: {float((g('heads_sel') - g('clean')).sum() / (g('req_mask') - g('clean')).sum()):+.2f}")
print("\n== 4e. logit lens (tokens pushed up / down), every 6th layer")
for l in range(0, NL, 6):
    L_ = R["lens"][str(l)]
    print(f"  L{l:2d} mean footprint up {L_['mean_footprint']['up'][:8]} down {L_['mean_footprint']['down'][:6]}")
    print(f"       first direction up {L_['first_direction']['up'][:8]}")


# ---------------------------------------------------------------- 4f-h. subspace structure, goal-only subspace, tokens
print("\n== 4f. principal-angle spectrum across domains (cosines of the 10 angles, mean over domain pairs) and tracking")
def topk(X, k):
    return np.linalg.svd(X, full_matrices=False)[2][:k]
for name, idx in (("early", g3[0]), ("middle", g3[1]), ("late", g3[2])):
    for c in ("goal", "neutral"):
        spec = []
        for l in idx:
            U = {h: topk(unit(FR[c][kind_of == h, l]), 9) for h in KINDS}
            spec.append(np.mean([np.linalg.svd(U[a] @ U[b].T, compute_uv=False) for i, a in enumerate(KINDS) for b in KINDS[i + 1:]], 0))
        print(f"  {name:6s} {'request' if c == 'goal' else 'irrelevant':10s}: " + " ".join(f"{v:.2f}" for v in np.mean(spec, 0)))
trk = [np.linalg.svd(topk(unit(FR["goal"][:, l]), 5) @ topk(unit(FR["goal"][:, l + 3]), 5).T, compute_uv=False).mean() for l in range(NL - 3)]
print("  request subspace, layer l vs l+3 (mean cosine): " + " ".join(f"L{l} {trk[l]:.2f}" for l in range(0, NL - 3, 3)))
print("\n== 4g. goal-only subspace (fit on four domains): held-out share inside it")
for l in range(0, NL, 3):
    sh = {"request": [], "fact": [], "irrelevant": []}
    for h in KINDS:
        tr, te = kind_of != h, kind_of == h
        ur, uf, un = (topk(unit(FR[c][tr, l]), 5) for c in ("goal", "fact", "neutral"))
        Q = np.linalg.qr(np.concatenate([uf, un]).T)[0]
        rr = unit(FR["goal"][tr, l]); rr = rr - (rr @ Q) @ Q.T
        ug = topk(rr, 5)
        for c, nm in (("goal", "request"), ("fact", "fact"), ("neutral", "irrelevant")):
            sh[nm] += (((unit(FR[c][te, l]) @ ug.T) ** 2).sum(1)).tolist()
    print(f"  L{l:2d}: request {np.mean(sh['request']):.3f}  fact {np.mean(sh['fact']):.3f}  irrelevant {np.mean(sh['irrelevant']):.3f}")
print("\n== 4h. goal-dependent and fact-dependent tokens; double dissociation")
byk = {r["key"]: r for r in P}
gd, fd = {}, {}
for k in keys:
    cl = np.array(byk[k]["classes"]); ok = (cl == 1) | (cl == 3); ok[0] = False
    t = lambda c: np.array(I[k][c]["tok"])
    dr, df, di = t("req_mask") - t("clean"), t("fact_mask") - t("clean"), t("irr_mask") - t("clean")
    gd[k] = ok & (dr <= -0.5) & (np.abs(df) < 0.1) & (np.abs(di) < 0.1)
    fd[k] = ok & (df <= -0.5) & (np.abs(dr) < 0.1) & (np.abs(di) < 0.1)
print(f"  goal-dependent tokens per task: mean {np.mean([gd[k].sum() for k in keys]):.1f} (tasks with any {sum(gd[k].any() for k in keys)}/50); "
      f"fact-dependent: mean {np.mean([fd[k].sum() for k in keys]):.1f} (tasks with any {sum(fd[k].any() for k in keys)}/50)")
def on(c, mask):
    return np.array([(np.array(I[k][c]["tok"]) - np.array(I[k]["clean"]["tok"]))[mask[k]].mean() if mask[k].any() else np.nan for k in keys])
both = np.array([gd[k].any() and fd[k].any() for k in keys])
gg, gf = on("all_gonly", gd)[both], on("all_gonly", fd)[both]
fg, ff = on("all_fonly", gd)[both], on("all_fonly", fd)[both]
a1, a2 = sign_test(gf, gg), sign_test(fg, ff)
print(f"  goal-only removal: goal-dependent {np.mean(gg):+.3f}, fact-dependent {np.mean(gf):+.3f}; fact-only removal: goal-dependent "
      f"{np.mean(fg):+.3f}, fact-dependent {np.mean(ff):+.3f} (tasks with both: {int(both.sum())})")
print(f"  D1 VERDICT (double dissociation): {'PASS' if a1[2] <= 0.05 and a2[2] <= 0.05 else 'NOT SHOWN'} (goal-only hits goal tokens "
      f"harder {a1[0]}-{a1[1]} p {a1[2]:.4f}; fact-only hits fact tokens harder {a2[0]}-{a2[1]} p {a2[2]:.4f})")
hasg = np.array([gd[k].any() for k in keys])
print("  on goal-dependent tokens only (tasks with any): mean change vs clean")
for c in ("req_mask", "all_req", "all_irr", "all_size", "all_gonly", "all_fonly", "grp0_req", "grp1_req", "grp2_req",
          "grp0_gonly", "grp1_gonly", "grp2_gonly", "neu_sel", "neu_rand", "heads_sel", "heads_rand"):
    print(f"    {c:11s} {np.nanmean(on(c, gd)[hasg]):+.3f}")
x = sign_test(on("all_irr", gd)[hasg], on("all_req", gd)[hasg]); y = sign_test(on("all_size", gd)[hasg], on("all_req", gd)[hasg])
print(f"  N1 on goal-dependent tokens: U_R vs U_N {x[0]}-{x[1]} p {x[2]:.4f}; U_R vs size-matched random {y[0]}-{y[1]} p {y[2]:.4f}")
