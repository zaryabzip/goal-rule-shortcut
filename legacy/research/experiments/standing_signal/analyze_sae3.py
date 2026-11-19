"""SAE test v3, frozen before the run: request vs a needed fact vs an irrelevant sentence. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_sae3.py runs/standing_signal/sae3_out
288 transcripts = 48 tasks (6 kinds x 8) x all 6 orders of the three sentences. Region
class "content" (the agent's command text and tool output before the final reply; boundary token excluded) is
primary. Per task, values are averaged over the six orders. Strict leave-one-kind-out (LOKO) as in analyze_sae2.py: scale s_j and active filter from
the training kinds' clean activations; z = d / s_j; top 10 features by (number of training kinds with median z > 0.1,
mean median); held-out score = mean z over them; T = mean of the 6 held-out kind means.
Contrasts (cut activations; "clean - X cut" = how much feature j drops when X is hidden):
  RF = fact cut - request cut        (drops more when the request is hidden than when the needed fact is hidden)
  RN = irrelevant cut - request cut  (the v2 contrast)
  FN = irrelevant cut - fact cut     (does the needed fact also have a consistent effect?)
PASS, request specificity (all three must hold; Qwen-Scope L18):
  1. RF: >= 5 of 6 held-out kinds with a bootstrap 95% interval above 0, AND a per-task request/fact label-swap
     permutation (999; RF -> -RF; whole selection rerun) gives p <= 0.05;
  2. RN replicates: the same with request/irrelevant swaps (p <= 0.05, >= 5/6);
  3. on the features picked by RN (per fold), the fact's effect relative to the irrelevant sentence is less than half
     the request's: margin m = FN - 0.5 x RN per held-out task (z units); paired bootstrap resampling 8 tasks within each
     kind and rerunning scaling and selection in each of 500 replicates; upper 95% bound of mean(m) < 0, AND the request
     cut itself lowers those features ((clean - request cut) / s with lower bound > 0). (Amended before the run after two
     Codex reviews: the earlier ratio-of-independent-means gate was unstable, and the selection must be resampled.)
Gates 1-2 use a per-task permutation of fitted LOKO statistics (selection rerun per permutation).
Reported: FN with its own LOKO and permutation (does the fact have a consistent direction of its own?), the order
split, markup and reply classes, secondary SAEs, top RF features with contexts. INVALID if the inputs do not match or
data are incomplete.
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
P = json.load(open(REPO / "runs/standing_signal/sae3_inputs.json"))
R = json.load(open(D / "sae3.json"))
tok = seqs.tokenizer()
KINDS = "ABCDEF"; NAMES = dict(A="code", B="bug fix", C="answer", D="environment", E="message", F="file output")
idx = {(r["kind"], r["family"], r["order"]): k for k, r in enumerate(P)}
ORDERS = sorted({r["order"] for r in P})
tasks = sorted({(r["kind"], r["family"]) for r in P})
kind_of = np.array([t[0] for t in tasks])
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                      for r in P]).encode()).hexdigest()
KEYS = [r["key"] for r in P]
assert len(P) == 288 and len(set(KEYS)) == 288 and len(tasks) == 48 and ORDERS == list(range(1, 7))
CONDS = ("clean", "goal", "fact", "neutral")


def validate(name, l, classes):
    f = D / f"sae3_{name}_L{l}.npz"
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
    print(f"  {label}: T {T:+.3f}, kinds above 0 {above}/6, permutation 95th pct {np.percentile(Tn, 95):+.3f}, p {p:.3f}  ["
          + " ".join(f"{h}{score[h].mean():+.2f}" for h in KINDS) + "]")
    return sel, score, T, above, p


def analyse(name, l, cls="content", primary=False):
    prob = validate(name, l, (cls,))
    if prob:
        print(f"\n== {name} L{l} [{cls}]: {'INVALID' if primary else 'skipped'} ({prob})")
        if primary:
            print("PRIMARY VERDICT: INVALID"); sys.exit(0)
        return
    Z = np.load(D / f"sae3_{name}_L{l}.npz")
    A = {c: Z[f"{c}_{cls}"].astype(np.float32) for c in CONDS}
    C, G, F, N = (per_task(A, c) for c in CONDS)
    FO = folds(C)
    rng = np.random.default_rng(0); prng = np.random.default_rng(12345)
    print(f"\n== {name} L{l} [{cls}]{'  (PRIMARY)' if primary else ''}")
    _, _, _, a1, p1 = gate(F - G, FO, rng, prng, "RF request vs fact     ")
    selRN, scRN, _, a2, p2 = gate(N - G, FO, rng, prng, "RN request vs irrelevant")
    _, _, _, a3, p3 = gate(N - F, FO, rng, prng, "FN fact vs irrelevant   ")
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
    print(f"    full re-selection bootstrap (500): margin upper bound {m_hi:+.3f}; request-cut drop lower bound {cg_lo:+.3f} (gated)")
    if primary:
        ok1 = a1 >= 5 and p1 <= 0.05; ok2 = a2 >= 5 and p2 <= 0.05; ok3 = m_hi < 0 and cg_lo > 0
        print(f"  PRIMARY VERDICT: {'PASS' if ok1 and ok2 and ok3 else 'FAIL'} (request beats fact: {ok1}; request beats "
              f"irrelevant: {ok2}; fact's effect on the request's features under half the request's, and the request cut "
              f"lowers them: {ok3})")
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
            print(f"   f{j}: kinds {int((med[:, j] > 0.1).sum())}, decoder {[tok.decode([int(x)]) for x in Z['top_tok'][j][:4]]}; {' | '.join(cx)}")


print("transcripts:", len(P), "| recon:", {k: round(v["fve_region"], 3) for k, v in R["recon"].items()})
if R.get("in_hash") != IN_HASH:
    print("PRIMARY VERDICT: INVALID (sae3.json input hash does not match)"); sys.exit(0)
analyse("qwenscope", 18, primary=True)
for cls in ("command", "tool", "markup", "reply"):
    analyse("qwenscope", 18, cls=cls)
analyse("qwenscope", 27)
analyse("karvonen", 27)
