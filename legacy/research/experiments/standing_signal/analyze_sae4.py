"""SAE test v4, frozen before the run: goals (end results) in five real domains. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_sae4.py runs/standing_signal/sae4_out
300 transcripts = 50 tasks (5 domains x 10: coding, machine learning, finance, science, engineering) x all 6 orders of
the three sentences (request, needed fact, irrelevant remark). Judged at the field standard (user, 11 Nov): held-out
domains against a matched unrelated control; look-alike checks (the needed fact) are characterization, not a gate.
Region class "content" (the agent's command text and tool output before the final reply) is primary. Per task, values
are averaged over the six orders. Strict leave-one-domain-out (LODO) as in analyze_sae3.py.
PRIMARY 1, SAE features (Qwen-Scope L18): RN = irrelevant cut - request cut (features that drop more when the request is
  hidden than when the irrelevant remark is hidden), top 10 picked on 4 domains, scored on the held-out domain.
  PASS = >= 4 of 5 held-out domains with a bootstrap 95% interval above 0 AND a per-task request/irrelevant label-swap
  permutation (999, selection rerun) p <= 0.05 AND hiding the request itself lowers the RN features on the held-out
  domains (clean - request cut; full re-selection bootstrap lower bound > 0; Codex review 12 Nov).
HIDDEN STATES (characterization, demoted from primary after two Codex reviews: any share statistic of this kind still
  passes when only the noise differs between the two footprints): per task the footprint f = mean over the content positions of (clean -
  cut), averaged over orders, unit length. LODO: U_R = the top 5 directions (SVD) of the training domains' request
  footprints, U_N = the same for their irrelevant-remark footprints. For each held-out request footprint f_R:
  d = |U_R f_R|^2 - |U_N f_R|^2 (the same target vector in both terms, so the noise of the held-out footprint cancels;
  Codex review 12 Nov: comparing each footprint's share in its own directions passes on unequal noise alone).
  Reported with a permutation p and per-domain intervals, and with the footprint norms and each footprint's own
  held-out consistency, so unequal noise can be seen; no verdict.
VERDICT = PRIMARY 1 (SAE features); INVALID if it cannot be computed. A per-feature mean difference is not raised by
  noise alone; it is raised when hiding the request moves the same features more than hiding the irrelevant remark.
Known limits (stated before the run): the irrelevant remarks are declarative remarks about the office or the folder
  (6 families, 2 with numbers), so wording and speech act differ from the request; their families are spread unevenly
  over domains (assigned round-robin); the permutation tests RN alone (the request-cut drop is a bootstrap condition);
  domain intervals are conditional on the fitted folds; no power or minimum-detectable-effect simulation beyond the
  fake-data checks (no effect, planted effect, shared effect).
Characterization (reported, no verdict): RF (request vs fact) and FN (fact vs irrelevant) with their own LODO and
permutation; on the RN features the drops when each sentence is hidden and the margin FN - 0.5 RN; the hidden-state
shares for the fact; the order split; early / middle / late thirds of the content positions (does the effect last
through the later work?); the command, tool, markup and reply classes; secondary SAEs and layer 27; top RN and RF
features with contexts. Scope: teacher-forced scripted runs (influence during the agent's later work), not autonomous
goal maintenance. INVALID if the inputs do not match or data are incomplete.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seqs  # noqa: E402

D = Path(sys.argv[1]); REPO = HERE.parents[1]
P = json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))
R = json.load(open(D / "sae4.json"))
tok = seqs.tokenizer()
KINDS = "CMFSE"; NAMES = dict(C="coding", M="ML", F="finance", S="science", E="engineering")
idx = {(r["kind"], r["family"], r["order"]): k for k, r in enumerate(P)}
ORDERS = sorted({r["order"] for r in P})
tasks = sorted({(r["kind"], r["family"]) for r in P})
kind_of = np.array([t[0] for t in tasks])
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                      for r in P]).encode()).hexdigest()
KEYS = [r["key"] for r in P]
assert len(P) == 300 and len(set(KEYS)) == 300 and len(tasks) == 50 and ORDERS == list(range(1, 7))
CONDS = ("clean", "goal", "fact", "neutral")


def validate(name, l, classes):
    f = D / f"sae4_{name}_L{l}.npz"
    if not f.exists():
        return f"missing {f.name}"
    Z = np.load(f)
    if "in_hash" not in Z.files or "keys" not in Z.files or str(Z["in_hash"]) != IN_HASH or list(Z["keys"]) != KEYS:
        return "input hash or key order does not match"
    for c in CONDS:
        for cl in classes:
            k = f"{c}_{cl}"
            if k not in Z.files or Z[k].shape[0] != len(P) or not np.isfinite(Z[k].astype(np.float32)).all():
                return f"bad or missing array {k}"
    return None


def boot(x, rng, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_task(A, c, orders=None):
    return np.stack([np.mean([A[c][idx[(t[0], t[1], o)]] for o in (orders or ORDERS)], 0) for t in tasks])


def folds(clean):
    out = {}
    for h in KINDS:
        tr = kind_of != h
        out[h] = (clean[tr].mean(0) + 1e-3, (clean[tr] > 0).mean(0) >= 0.25)
    return out


def select(d, FO):
    sel, score = {}, {}
    for h in KINDS:
        s, active = FO[h]
        z = d / s
        med = np.stack([np.median(z[kind_of == kd], 0) for kd in KINDS if kd != h])
        cnt = (med > 0.1).sum(0); mean = med.mean(0)
        cand = np.where(active)[0]
        order = cand[np.lexsort((-mean[cand], -cnt[cand]))]
        assert len(order) >= 10, f"fewer than 10 candidate features in fold {h}"
        sel[h] = order[:10]
        score[h] = z[kind_of == h][:, sel[h]].mean(1)
    return sel, score


def stat(score):
    return float(np.mean([score[h].mean() for h in KINDS]))


def gate(d, FO, rng, prng, label):
    sel, score = select(d, FO)
    T = stat(score); above = sum(boot(score[h], rng)[1] > 0 for h in KINDS)
    Tn = [stat(select(d * prng.choice([-1.0, 1.0], len(tasks))[:, None], FO)[1]) for _ in range(999)]
    p = (1 + sum(t >= T for t in Tn)) / 1000
    print(f"  {label}: T {T:+.3f}, domains above 0 {above}/5, permutation 95th pct {np.percentile(Tn, 95):+.3f}, p {p:.3f}  ["
          + " ".join(f"{h}{score[h].mean():+.2f}" for h in KINDS) + "]")
    return sel, score, T, above, p


def analyse(name, l, cls="content", primary=False):
    prob = validate(name, l, (cls,))
    if prob:
        print(f"\n== {name} L{l} [{cls}]: {'INVALID' if primary else 'skipped'} ({prob})")
        if primary:
            print("PRIMARY VERDICT: INVALID\nOVERALL VERDICT: INVALID"); sys.exit(0)
        return
    Z = np.load(D / f"sae4_{name}_L{l}.npz")
    A = {c: Z[f"{c}_{cls}"].astype(np.float32) for c in CONDS}
    C, G, F, N = (per_task(A, c) for c in CONDS)
    FO = folds(C)
    rng = np.random.default_rng(0); prng = np.random.default_rng(12345)
    print(f"\n== {name} L{l} [{cls}]{'  (PRIMARY)' if primary else ''}")
    selRN, scRN, _, a2, p2 = gate(N - G, FO, rng, prng, "RN request vs irrelevant (primary)")
    _, _, _, a1, p1 = gate(F - G, FO, rng, prng, "RF request vs fact (characterization)")
    _, _, _, a3, p3 = gate(N - F, FO, rng, prng, "FN fact vs irrelevant (characterization)")
    # rule 3: on RN-picked features, fact effect vs half the request effect (paired, within-kind resampling)
    fn_on = np.concatenate([((N - F)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
    rn_on = np.concatenate([scRN[h] for h in KINDS])
    cg_on = np.concatenate([((C - G)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
    cf_on = np.concatenate([((C - F)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
    cn_on = np.concatenate([((C - N)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
    kin = np.concatenate([[h] * int((kind_of == h).sum()) for h in KINDS])
    groups = [np.where(kin == h)[0] for h in KINDS]
    m = fn_on - 0.5 * rn_on
    bm, bcg = [], []
    for _ in range(4000):
        ii = np.concatenate([rng.choice(g, len(g)) for g in groups])
        bm.append(m[ii].mean()); bcg.append(cg_on[ii].mean())
    m_hi = float(np.percentile(bm, 97.5)); cg_lo = float(np.percentile(bcg, 2.5))
    print(f"  on the request-vs-irrelevant features: hide request {cg_on.mean():+.3f}, hide fact {cf_on.mean():+.3f}, hide "
          f"irrelevant {cn_on.mean():+.3f} (drops, z units); FN/RN = {fn_on.mean() / rn_on.mean():+.3f} (descriptive); margin "
          f"FN - 0.5 RN {m.mean():+.3f}, upper bound {m_hi:+.3f}; request-cut drop lower bound {cg_lo:+.3f}")
    print("    by kind (FN, RN, margin; ratio undefined when RN <= 0): " + "  ".join(
        f"{NAMES[h]} {fn_on[kin == h].mean():+.2f}/{rn_on[kin == h].mean():+.2f}/{m[kin == h].mean():+.2f}"
        + (f" ({fn_on[kin == h].mean() / rn_on[kin == h].mean():+.2f})" if rn_on[kin == h].mean() > 0 else " (undefined)") for h in KINDS))
    # full re-selection bootstrap for rule 3 (Codex recheck): resample tasks within each kind, recompute folds and the
    # RN selection, then the margin and the request-cut drop on the held-out tasks
    bm2, bcg2 = [], []
    brng = np.random.default_rng(777)
    for _ in range(500):
        ii = np.concatenate([brng.choice(np.where(kind_of == h)[0], int((kind_of == h).sum())) for h in KINDS])
        Cb, Gb, Fb, Nb = C[ii], G[ii], F[ii], N[ii]
        kb = kind_of[ii]
        FOb = {}
        for h in KINDS:
            tr = kb != h
            FOb[h] = (Cb[tr].mean(0) + 1e-3, (Cb[tr] > 0).mean(0) >= 0.25)
        mm, cc = [], []
        for h in KINDS:
            s_, active = FOb[h]
            z = (Nb - Gb) / s_
            med = np.stack([np.median(z[kb == kd], 0) for kd in KINDS if kd != h])
            cnt = (med > 0.1).sum(0); mean = med.mean(0); cand = np.where(active)[0]
            sel_h = cand[np.lexsort((-mean[cand], -cnt[cand]))][:10]
            te = kb == h
            rn_b = ((Nb - Gb)[te][:, sel_h] / s_[sel_h]).mean(1); fn_b = ((Nb - Fb)[te][:, sel_h] / s_[sel_h]).mean(1)
            cg_b = ((Cb - Gb)[te][:, sel_h] / s_[sel_h]).mean(1)
            mm.append(fn_b - 0.5 * rn_b); cc.append(cg_b)
        bm2.append(np.concatenate(mm).mean()); bcg2.append(np.concatenate(cc).mean())
    m_hi = float(np.percentile(bm2, 97.5)); cg_lo = float(np.percentile(bcg2, 2.5))
    print(f"    full re-selection bootstrap (500): margin upper bound {m_hi:+.3f}; request-cut drop lower bound {cg_lo:+.3f} (characterization)")
    if primary:
        ok2 = a2 >= 4 and p2 <= 0.05 and cg_lo > 0
        VERD["sae"] = ok2
        print(f"  PRIMARY 1 VERDICT (SAE features, held-out domains vs the matched irrelevant remark): {'PASS' if ok2 else 'FAIL'} "
              f"(domains above 0: {a2}/5, need 4; p {p2:.3f}, need <= 0.05; request-cut drop lower bound {cg_lo:+.3f}, need > 0)")
        for b in ("content_b0", "content_b1", "content_b2"):
            if validate(name, l, (b,)) is None:
                Ab = {c: Z[f"{c}_{b}"].astype(np.float32) for c in CONDS}
                Cb, Gb, Fb, Nb = (per_task(Ab, c) for c in CONDS)
                rnb = np.concatenate([((Nb - Gb)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
                cgb = np.concatenate([((Cb - Gb)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
                print(f"  {['early', 'middle', 'late'][int(b[-1])]} third of the content: RN on the RN features {boot(rnb, rng)}; "
                      f"request-cut drop {cgb.mean():+.3f}")
        s_all = C.mean(0) + 1e-3; zr = (N - G) / s_all
        medr = np.stack([np.median(zr[kind_of == kd], 0) for kd in KINDS]); actr = (C > 0).mean(0) >= 0.25
        candr = np.where(actr)[0]; topr = candr[np.lexsort((-medr.mean(0)[candr], -(medr > 0.1).sum(0)[candr]))][:10]
        print("  top RN features (picked on all domains; decoder tokens):")
        for j in topr:
            print(f"   f{j}: domains {int((medr[:, j] > 0.1).sum())}, decoder {[tok.decode([int(x)]) for x in Z['top_tok'][j][:4]]}")
        selRF, _ = select(F - G, FO)
        for o in ORDERS:
            perm = next(r["perm"] for r in P if r["order"] == o)
            Co, Go, Fo, No = (per_task(A, c, [o]) for c in CONDS)
            rf = np.concatenate([((Fo - Go)[kind_of == h][:, selRF[h]] / FO[h][0][selRF[h]]).mean(1) for h in KINDS])
            rn = np.concatenate([((No - Go)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
            fn = np.concatenate([((No - Fo)[kind_of == h][:, selRN[h]] / FO[h][0][selRN[h]]).mean(1) for h in KINDS])
            print(f"  order {o} {'/'.join(x[0] for x in perm)}: RF {rf.mean():+.3f}  RN {rn.mean():+.3f}  FN on RN features {fn.mean():+.3f}")
        s_all = C.mean(0) + 1e-3; z = (F - G) / s_all
        med = np.stack([np.median(z[kind_of == kd], 0) for kd in KINDS]); act = (C > 0).mean(0) >= 0.25
        cand = np.where(act)[0]; top = cand[np.lexsort((-med.mean(0)[cand], -(med > 0.1).sum(0)[cand]))][:10]
        print("  top RF features (contexts: 4 different tasks with the highest clean content activation):")
        for j in top:
            ks, seen = [], set()
            for k in np.argsort(-Z["fmax"][:, j].astype(np.float32)):
                if P[k]["family"] not in seen:
                    seen.add(P[k]["family"]); ks.append(k)
                if len(ks) == 4:
                    break
            cx = [repr(tok.decode(P[k]["ids"][max(0, int(Z["farg"][k, j]) - 6):int(Z["farg"][k, j])]) + "[["
                       + tok.decode(P[k]["ids"][int(Z["farg"][k, j]):int(Z["farg"][k, j]) + 1]) + "]]") for k in ks]
            print(f"   f{j}: domains {int((med[:, j] > 0.1).sum())}, decoder {[tok.decode([int(x)]) for x in Z['top_tok'][j][:4]]}; {' | '.join(cx)}")


def raw_leg(l, primary=False):
    f = D / "sae4_raw.npz"
    if not f.exists():
        print(f"\n== hidden states L{l}: {'INVALID' if primary else 'skipped'} (missing sae4_raw.npz)"); return
    Z = np.load(f)
    need = [f"foot_{c}_L{l}{sfx}" for c in ("goal", "fact", "neutral") for sfx in ("", "_b0", "_b1", "_b2")]
    if any(n not in Z.files for n in need + ["in_hash", "keys"]) or str(Z["in_hash"]) != IN_HASH or list(Z["keys"]) != KEYS:
        print(f"\n== hidden states L{l}: INVALID (input hash, keys or arrays)"); return
    A = {c: Z[f"foot_{c}_L{l}"].astype(np.float64) for c in ("goal", "fact", "neutral")}
    allf = [Z[n].astype(np.float64) for n in need]
    if not all(np.isfinite(a).all() and a.shape == (300, 4096) and (np.linalg.norm(a, axis=1) > 1e-6).all() for a in allf):
        print(f"\n== hidden states L{l}: INVALID (bad arrays)"); return
    CG, CF, CN = (per_task(A, c) for c in ("goal", "fact", "neutral"))      # footprints clean - cut, mean over orders
    for X in (CG, CF, CN):
        if (np.linalg.norm(X, axis=1) < 1e-6).any():
            print(f"\n== hidden states L{l}: INVALID (a zero footprint)"); return
    unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    fR, fF, fN = unit(CG), unit(CF), unit(CN)
    raw_norm = {n: np.linalg.norm(X, axis=1) for n, X in (("request", CG), ("fact", CF), ("irrelevant", CN))}

    def shares(fa, fb, target=None):
        """per held-out task: share of the held-out fa footprint (or `target`) inside the top-5 directions of the
        training domains' fa footprints, minus its share inside the training domains' fb directions."""
        out = {}
        for h in KINDS:
            tr, te = kind_of != h, kind_of == h
            Ua = np.linalg.svd(fa[tr], full_matrices=False)[2][:5]; Ub = np.linalg.svd(fb[tr], full_matrices=False)[2][:5]
            x = (fa if target is None else target)[te]
            out[h] = ((x @ Ua.T) ** 2).sum(1) - ((x @ Ub.T) ** 2).sum(1)
        return out

    def T_of(sc):
        return float(np.mean([sc[h].mean() for h in KINDS]))
    rng = np.random.default_rng(1); prng = np.random.default_rng(54321)
    print(f"\n== hidden states L{l} (characterization): footprint norms (median) request "
          f"{np.median(raw_norm['request']):.2f}, fact {np.median(raw_norm['fact']):.2f}, irrelevant {np.median(raw_norm['irrelevant']):.2f}")
    res = {}
    for label, fa, fb in (("request vs irrelevant", fR, fN), ("request vs fact (characterization)", fR, fF),
                          ("fact vs irrelevant (characterization)", fF, fN)):
        sc = shares(fa, fb); T = T_of(sc)
        above = sum(boot(sc[h], rng)[1] > 0 for h in KINDS)
        Tn = []
        for _ in range(999):
            sw = prng.random(len(tasks)) < 0.5
            a2 = np.where(sw[:, None], fb, fa); b2 = np.where(sw[:, None], fa, fb)
            Tn.append(T_of(shares(a2, b2)))
        p = (1 + sum(t >= T for t in Tn)) / 1000
        print(f"  {label}: d {T:+.3f}, domains above 0 {above}/5, permutation 95th pct {np.percentile(Tn, 95):+.3f}, p {p:.3f}  ["
              + " ".join(f"{h}{sc[h].mean():+.3f}" for h in KINDS) + "]")
        res[label] = (above, p)
    for n, X in (("request", fR), ("fact", fF), ("irrelevant", fN)):
        sh = {h: None for h in KINDS}
        for h in KINDS:
            tr, te = kind_of != h, kind_of == h
            U = np.linalg.svd(X[tr], full_matrices=False)[2][:5]
            sh[h] = ((X[te] @ U.T) ** 2).sum(1).mean()
        print(f"    held-out share of the {n} footprint in its own 5 directions: " + " ".join(f"{h} {sh[h]:.3f}" for h in KINDS))
    old = {h: ((fR[kind_of == h] @ np.linalg.svd(fR[kind_of != h], full_matrices=False)[2][:5].T) ** 2).sum(1)
                                  - ((fN[kind_of == h] @ np.linalg.svd(fN[kind_of != h], full_matrices=False)[2][:5].T) ** 2).sum(1) for h in KINDS}
    print(f"    (own-share version, request in its directions minus irrelevant in its own: {T_of(old):+.3f}; noise-sensitive, descriptive)")
    for sfx, nm in (("_b0", "early"), ("_b1", "middle"), ("_b2", "late")):
        tb = unit(per_task({"goal": Z[f"foot_goal_L{l}{sfx}"].astype(np.float64)}, "goal"))
        sc = shares(fR, fN, target=tb)
        print(f"    {nm} third: held-out request footprint, request directions minus irrelevant directions {T_of(sc):+.3f} ["
              + " ".join(f"{h}{sc[h].mean():+.3f}" for h in KINDS) + "]")



VERD = {}
print("transcripts:", len(P), "| recon:", {k: round(v["fve_region"], 3) for k, v in R["recon"].items()})
if R.get("in_hash") != IN_HASH:
    print("PRIMARY VERDICT: INVALID (sae4.json input hash does not match)\nOVERALL VERDICT: INVALID"); sys.exit(0)
analyse("qwenscope", 18, primary=True)
print("OVERALL VERDICT: " + ("INVALID (primary could not be computed)" if "sae" not in VERD else ("PASS" if VERD["sae"] else "FAIL")))
raw_leg(18)
raw_leg(27)
for cls in ("command", "tool", "markup", "reply"):
    analyse("qwenscope", 18, cls=cls)
analyse("qwenscope", 27)
analyse("karvonen", 27)
