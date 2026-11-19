"""SAE test v2, frozen before the run (matched neutral control; permutation gate; Codex-reviewed design). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_sae2.py runs/standing_signal/sae2_out
Data: 192 transcripts = 48 tasks (6 goal kinds x 8) x {request, statement} x {goal first, goal second}; a complete
neutral sentence matched to the goal in token length (within 3) sits in the other slot. Primary region class:
"content" = command text and tool output before the final reply (markup and the final reply reported separately).
Per transcript and feature j (primary SAE: Qwen-Scope L18):  d = (clean - goal cut) - (clean - neutral cut)
 = neutral-cut activation - goal-cut activation. Per task (request): d averaged over the two orders.
Strict leave-one-kind-out (LOKO): in each fold, scale s_j = mean clean activation over the TRAINING tasks (+1e-3) and
active = clean activation > 0 in >= 25% of the training tasks; z = d / s_j; features ranked lexicographically by (number
of training kinds with median z > 0.1, mean of the medians); top 10; held-out score per task = mean z over them.
Statistic T = mean over the 6 held-out kinds of their mean task score.
Permutation null: per task, one swap bit for the goal/neutral labels (both orders together: d -> -d); the whole LOKO
selection is rerun; 999 permutations; p = (1 + #(T_null >= T_obs)) / 1000.
PASS (both): (1) >= 5 of 6 held-out kinds with a bootstrap 95% interval (8 tasks) above 0; (2) permutation p <= 0.05.
INVALID (not FAIL) if any of the 192 transcripts is missing or an array is not finite.
Descriptive only: sign-reversed selection; request-form interaction ((goal drop - neutral drop) request - (same)
statement) on the selected features against 200 random prevalence-matched feature sets; goal-first vs goal-second
(each task scored with its own held-out fold's selection); markup and reply classes; neutral-family breakdown;
secondary SAEs; top features with several contexts.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seqs  # noqa: E402

D = Path(sys.argv[1]); REPO = HERE.parents[1]
P = json.load(open(REPO / "runs/standing_signal/sae2_inputs.json"))
R = json.load(open(D / "sae2.json"))
tok = seqs.tokenizer()
KINDS = "ABCDEF"; NAMES = dict(A="algorithm", B="bugfix", C="answer", D="environment", E="message", F="file output")
idx = {(r["kind"], r["family"], r["variant"], r["order"]): k for k, r in enumerate(P)}
tasks = sorted({(r["kind"], r["family"]) for r in P})
import hashlib
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"]] for r in P]).encode()).hexdigest()
KEYS = [r["key"] for r in P]


def validate(name, l, classes):
    """artifact identity and completeness, checked before any analysis."""
    f = D / f"sae2_{name}_L{l}.npz"
    if not f.exists():
        return f"missing {f.name}"
    Z = np.load(f)
    if "in_hash" not in Z.files or "keys" not in Z.files or str(Z["in_hash"]) != IN_HASH or list(Z["keys"]) != KEYS:
        return "input hash or key order does not match the inputs"
    for c in ("clean", "goal", "neutral"):
        for cl in classes:
            k = f"{c}_{cl}"
            if k not in Z.files:
                return f"missing array {k}"
            a = Z[k]
            if a.shape[0] != len(P) or not np.isfinite(a.astype(np.float32)).all():
                return f"bad array {k} {a.shape}"
    return None


print("transcripts:", len(P), "| recon:", {k: (round(v["fve_region"], 3), v["n"]) for k, v in R["recon"].items()})
problem = validate("qwenscope", 18, ("content", "markup", "reply"))
if R.get("in_hash") != IN_HASH or problem:
    print("PRIMARY VERDICT: INVALID (" + (problem or "sae2.json input hash does not match") + ")")
    sys.exit(0)


def boot(x, rng, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def load(name, l, cls="content"):
    f = D / f"sae2_{name}_L{l}.npz"
    if not f.exists():
        return None
    Z = np.load(f)
    arrs = {c: Z[f"{c}_{cls}"].astype(np.float32) for c in ("clean", "goal", "neutral")}
    ok = all(a.shape[0] == len(P) and np.isfinite(a).all() for a in arrs.values())
    return Z, arrs, ok


def task_arrays(A):
    C, G, N = A["clean"], A["goal"], A["neutral"]
    d_req = np.stack([np.mean([N[idx[(t[0], t[1], "goal", o)]] - G[idx[(t[0], t[1], "goal", o)]] for o in (1, 2)], 0) for t in tasks])
    d_stm = np.stack([np.mean([N[idx[(t[0], t[1], "statement", o)]] - G[idx[(t[0], t[1], "statement", o)]] for o in (1, 2)], 0) for t in tasks])
    c_req = np.stack([np.mean([C[idx[(t[0], t[1], "goal", o)]] for o in (1, 2)], 0) for t in tasks])
    d_ord = {o: np.stack([N[idx[(t[0], t[1], "goal", o)]] - G[idx[(t[0], t[1], "goal", o)]] for t in tasks]) for o in (1, 2)}
    return d_req, d_stm, c_req, d_ord


kind_of = np.array([t[0] for t in tasks])


def folds(c_req):
    out = {}
    for h in KINDS:
        tr = kind_of != h
        s = c_req[tr].mean(0) + 1e-3
        active = (c_req[tr] > 0).mean(0) >= 0.25
        out[h] = (s, active)
    return out


def select(d, FO, sign=1):
    """per held-out kind: selected features (top 10) and per-task held-out scores."""
    sel, score = {}, {}
    for h in KINDS:
        s, active = FO[h]
        z = sign * d / s
        tr = kind_of != h
        med = np.stack([np.median(z[kind_of == kd], 0) for kd in KINDS if kd != h])
        cnt = (med > 0.1).sum(0); mean = med.mean(0)
        cand = np.where(active)[0]
        order = cand[np.lexsort((-mean[cand], -cnt[cand]))]
        assert len(order) >= 10
        sel[h] = order[:10]
        score[h] = z[kind_of == h][:, sel[h]].mean(1)
    return sel, score


def stat(score):
    return float(np.mean([score[h].mean() for h in KINDS]))


def analyse(name, l, primary=False, cls="content"):
    prob = validate(name, l, (cls,))
    if prob:
        print(f"\n== {name} L{l} {cls}: skipped ({prob})"); return
    got = load(name, l, cls)
    Z, A, ok = got
    rng = np.random.default_rng(0)
    d_req, d_stm, c_req, d_ord = task_arrays(A)
    FO = folds(c_req)
    sel, score = select(d_req, FO)
    T_obs = stat(score)
    above = {h: boot(score[h], rng) for h in KINDS}
    n_above = sum(v[1] > 0 for v in above.values())
    print(f"\n== {name} L{l} [{cls}]{'  (PRIMARY)' if primary else ''}: valid {ok}")
    for h in KINDS:
        a = above[h]
        print(f"  held out {NAMES[h]:12s}: mean z {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]")
    prng = np.random.default_rng(12345)
    if primary:
        Tn = []
        for _ in range(999):
            flip = prng.choice([-1.0, 1.0], len(tasks))[:, None]
            Tn.append(stat(select(d_req * flip, FO)[1]))
        p = (1 + sum(t >= T_obs for t in Tn)) / 1000
        print(f"  T = {T_obs:+.3f}; permutation null 95th pct {np.percentile(Tn, 95):+.3f}; p = {p:.3f}; kinds above 0: {n_above}/6")
        valid = ok and len(P) == 192
        verdict = "INVALID" if not valid else ("PASS" if n_above >= 5 and p <= 0.05 else "FAIL")
        print(f"  PRIMARY VERDICT: {verdict} (kinds above 0 >= 5: {n_above >= 5}; p <= 0.05: {p <= 0.05})")
    else:
        print(f"  T = {T_obs:+.3f}; kinds above 0: {n_above}/6")
    # descriptive: sign-reversed selection
    _, sc_r = select(d_req, FO, sign=-1)
    print(f"  sign-reversed selection (features that rise when the goal is hidden): T {stat(sc_r):+.3f}, kinds above 0 "
          f"{sum(boot(sc_r[h], rng)[1] > 0 for h in KINDS)}/6")
    if not primary:
        return
    # descriptive: request-form interaction vs random prevalence-matched features
    inter = (d_req - d_stm)
    obs, rnd = [], []
    for h in KINDS:
        s, active = FO[h]
        te = kind_of == h
        obs.append((inter[te][:, sel[h]] / s[sel[h]]).mean())
        prev = (c_req[kind_of != h] > 0).mean(0)
        pool = np.setdiff1d(np.where(active)[0], sel[h])
        bins = np.digitize(prev, np.quantile(prev[pool], [0.2, 0.4, 0.6, 0.8]))
        r_h = []
        for _ in range(200):
            pick = np.concatenate([prng.choice(pool[bins[pool] == bins[j]], 1) for j in sel[h]])
            r_h.append((inter[te][:, pick] / s[pick]).mean())
        rnd.append(r_h)
    rnd = np.array(rnd).mean(0)
    print(f"  request-form interaction on the selected features {np.mean(obs):+.3f}; random prevalence-matched sets: "
          f"median {np.median(rnd):+.3f}, 95th pct {np.percentile(rnd, 95):+.3f}")
    # descriptive: order split, each task with its own fold's selection
    for o in (1, 2):
        v = np.concatenate([(d_ord[o][kind_of == h][:, sel[h]] / FO[h][0][sel[h]]).mean(1) for h in KINDS])
        print(f"  goal {'first ' if o == 1 else 'second'}: mean z {v.mean():+.3f}")
    diff = np.concatenate([((d_ord[1] - d_ord[2])[kind_of == h][:, sel[h]] / FO[h][0][sel[h]]).mean(1) for h in KINDS])
    print(f"  first - second {boot(diff, rng)}")
    # neutral family breakdown (per task family of its neutral sentence)
    fam = {(P[k]["kind"], P[k]["family"]): P[k]["neutral_family"] for k in range(len(P)) if P[k]["variant"] == "goal"}
    allsc = {t: None for t in tasks}
    for h in KINDS:
        for t, v in zip([t for t in tasks if t[0] == h], score[h]):
            allsc[t] = v
    for f_ in range(4):
        v = [allsc[t] for t in tasks if fam[t] == f_]
        print(f"  neutral family {f_}: mean held-out score {np.mean(v):+.3f} (n {len(v)})")
    # features picked on all kinds, with contexts
    s_all = c_req.mean(0) + 1e-3; act_all = (c_req > 0).mean(0) >= 0.25
    z_all = d_req / s_all
    med = np.stack([np.median(z_all[kind_of == kd], 0) for kd in KINDS])
    cnt = (med > 0.1).sum(0); mean = med.mean(0); cand = np.where(act_all)[0]
    top = cand[np.lexsort((-mean[cand], -cnt[cand]))][:12]
    print("  top features picked on all kinds (contexts: 4 transcripts with the highest clean content activation):")
    for j in top:
        ks = np.argsort(-Z["fmax"][:, j].astype(np.float32))[:4]
        cx = []
        for k in ks:
            p_ = int(Z["farg"][k, j]); ids = P[k]["ids"]
            cx.append(repr(tok.decode(ids[max(0, p_ - 6):p_]) + "[[" + tok.decode(ids[p_:p_ + 1]) + "]]"))
        print(f"   f{j}: kinds {int(cnt[j])}, decoder points to {[tok.decode([int(x)]) for x in Z['top_tok'][j][:5]]}; "
              f"contexts {' | '.join(cx)}")


analyse("qwenscope", 18, primary=True)
for cls in ("markup", "reply"):
    analyse("qwenscope", 18, cls=cls)
analyse("qwenscope", 27)
analyse("karvonen", 27)
