"""Goal v4 (no SAEs), frozen before the run: the masking footprint across five domains and the model's own behaviour.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4.py runs/standing_signal/goal4_out [more shard dirs]
Evaluation criteria (agreed 11-12 Nov, relayed by the parent): the field's standard as a whole: a representation counts
when it holds on held-out tasks / domains, goes with the model's own behaviour, and ablation along it beats random or
unrelated controls; no single test decides; look-alike checks (the needed fact) are comparisons, not vetoes.
Component held: the contrast is the request visible vs hidden, so the signal is goal PRESENCE (a goal was stated), not
goal status or importance.
S1 HELD-OUT DIRECTIONAL CONSISTENCY (layer 18): per task the footprint (clean - request cut; mean over the content
  positions; averaged over the six orders; unit length). Leave one domain out: U_R = top 5 directions of the four
  training domains' request footprints, U_N = the same for their irrelevant-remark footprints. Held-out request
  footprint f: d = |U_R f|^2 - |U_N f|^2. PASS = >= 4 of 5 held-out domains with a bootstrap 95% interval above 0 AND a
  per-task request/irrelevant swap permutation (999, subspaces refit) p <= 0.05. Caveat printed with it (Codex, twice):
  d also rises when the irrelevant footprints are merely noisier; the footprint norms and each footprint's own held-out
  share are shown next to it. It shows consistency of direction across domains, not meaning; meaning comes from B1/B2.
B1 MASKING CHANGES BEHAVIOUR: from the agent's first check that fell short, the model continues on its own (at most 6
  commands, run for real; scored in an untouched copy of the task with only the editable file taken over). Primary
  outcome: goal met (the requested end result); "done" (goal met AND the needed fact applied) is also shown.
  PASS = goal met less often with the request hidden than with the irrelevant remark hidden (one-sided exact sign test
  on discordant tasks, p <= 0.05). The comparison with nothing hidden is reported, not gated.
B2 REMOVING THE SIGNAL CHANGES BEHAVIOUR: the request stays visible; at layers 9..30 the component along the held-out
  domain's U_R (fit on the other four domains) is removed after the request. PASS = goal met less often than with U_N
  removed (unrelated directions) and than with the same amount removed along a random
  direction (abl_size, norm-matched locally per position on its own run, not yoked to the abl_req run); two one-sided exact sign tests, each p <= 0.05. The comparison with nothing removed is reported, not gated. abl_rand (a random 5-dim
  subspace, removes far less) is characterization.
Not significant = NOT SHOWN (inconclusive; with 50 tasks, power is limited: 10 discordant pairs need 9-1).
Behaviour floor: if the clean continuation meets the goal in fewer than 15 of 50 tasks, B1 and B2 are INDETERMINATE.
INVALID if inputs do not match, the generation check failed, or any of the 350 runs is missing or cut by the deadline.
Reported last as a Board 9 row. Characterization: the fact (footprint shares; fact applied); other layers; thirds;
success by domain; removed amounts (prefix vs continuation); stop reasons; whether the branch-point projection on U_R
goes with success; example commands. Scope: the transcript before the branch is scripted; the continuation is the
model's own; ablation covers every position after the request (prefix included), so it tests total influence, not
maintenance during the continuation alone.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIRS = [Path(a) for a in sys.argv[1:]]; REPO = HERE.parents[1]
P = json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))
B = json.load(open(REPO / "runs/standing_signal/goal4_beh.json"))
KINDS = "CMFSE"; NAMES = dict(C="coding", M="ML", F="finance", S="science", E="engineering")
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                      for r in P]).encode()).hexdigest()
B_HASH = hashlib.sha256(json.dumps(B, sort_keys=True).encode()).hexdigest()
SRC_HASH = hashlib.sha256((HERE / "goal4_src.py").read_bytes()).hexdigest()
KEYS = [r["key"] for r in P]
tasks = sorted({(r["kind"], r["family"]) for r in P})
kind_of = np.array([t[0] for t in tasks])
tix = {t: [k for k, r in enumerate(P) if (r["kind"], r["family"]) == t] for t in tasks}
LAY = [9, 12, 15, 18, 21, 24, 27, 30]
CONDS = ["clean", "req_mask", "irr_mask", "abl_req", "abl_irr", "abl_size", "abl_rand"]
VERD = {}


def boot(x, rng, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_task(X):
    return np.stack([X[tix[t]].astype(np.float64).mean(0) for t in tasks])


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def top5(X):
    return np.linalg.svd(X, full_matrices=False)[2][:5]


def cross(fa, fb, target=None):
    out = {}
    for h in KINDS:
        tr, te = kind_of != h, kind_of == h
        Ua, Ub = top5(fa[tr]), top5(fb[tr])
        x = (fa if target is None else target)[te]
        out[h] = ((x @ Ua.T) ** 2).sum(1) - ((x @ Ub.T) ** 2).sum(1)
    return out


def own(fa):
    return {h: ((fa[kind_of == h] @ top5(fa[kind_of != h]).T) ** 2).sum(1) for h in KINDS}


def T_of(sc):
    return float(np.mean([sc[h].mean() for h in KINDS]))


def signal(Z, l, primary=False):
    need = [f"foot_{c}_L{l}{s}" for c in ("goal", "fact", "neutral") for s in ("", "_b0", "_b1", "_b2")]
    if any(n not in Z.files for n in need):
        print(f"\n== S1 layer {l}: {'INVALID' if primary else 'skipped'} (arrays missing)"); return
    A = {n: Z[n].astype(np.float64) for n in need}
    if not all(a.shape == (300, 4096) and np.isfinite(a).all() and (np.linalg.norm(a, axis=1) > 1e-6).all() for a in A.values()):
        print(f"\n== S1 layer {l}: {'INVALID' if primary else 'skipped'} (bad arrays)"); return
    fR, fF, fN = (unit(per_task(A[f"foot_{c}_L{l}"])) for c in ("goal", "fact", "neutral"))
    nR, nF, nN = (np.median(np.linalg.norm(per_task(A[f"foot_{c}_L{l}"]), axis=1)) for c in ("goal", "fact", "neutral"))
    rng = np.random.default_rng(1); prng = np.random.default_rng(54321)
    print(f"\n== S1 held-out directional consistency, layer {l}{'  (PRIMARY)' if primary else ''}: footprint norms (median) "
          f"request {nR:.2f}, fact {nF:.2f}, irrelevant {nN:.2f}")
    res = {}
    for label, fa, fb in (("request vs irrelevant", fR, fN), ("request vs fact (comparison)", fR, fF),
                          ("fact vs irrelevant (comparison)", fF, fN)):
        sc = cross(fa, fb); T = T_of(sc); above = sum(boot(sc[h], rng)[1] > 0 for h in KINDS)
        Tn = []
        for _ in range(999 if primary else 199):
            sw = prng.random(len(tasks)) < 0.5
            Tn.append(T_of(cross(np.where(sw[:, None], fb, fa), np.where(sw[:, None], fa, fb))))
        p = (1 + sum(t >= T for t in Tn)) / (len(Tn) + 1)
        print(f"  {label}: d {T:+.3f}, domains above 0 {above}/5, permutation 95th pct {np.percentile(Tn, 95):+.3f}, p {p:.3f}  ["
              + " ".join(f"{h}{sc[h].mean():+.3f}" for h in KINDS) + "]")
        res[label] = (above, p, T)
    oR, oF, oN = T_of(own(fR)), T_of(own(fF)), T_of(own(fN))
    print(f"  own held-out share (in its own training directions): request {oR:.3f}, fact {oF:.3f}, irrelevant {oN:.3f}")
    for s, nm in (("_b0", "early"), ("_b1", "middle"), ("_b2", "late")):
        sc = cross(fR, fN, target=unit(per_task(A[f"foot_goal_L{l}{s}"])))
        print(f"  {nm} third: held-out request footprint, request minus irrelevant directions {T_of(sc):+.3f} ["
              + " ".join(f"{h}{sc[h].mean():+.3f}" for h in KINDS) + "]")
    if primary:
        a_, p_, T_ = res["request vs irrelevant"]
        VERD["S1"] = "PASS" if a_ >= 4 and p_ <= 0.05 else "NOT SHOWN"
        print(f"  S1 VERDICT: {VERD['S1']} (domains above 0: {a_}/5, need 4; p {p_:.3f}, need <= 0.05). Caveat: also rises if "
              f"the irrelevant footprints are just noisier (own shares above); consistency of direction, not meaning.")


def sign_test(x, y):
    """one-sided exact sign test that x (bool per task) is True more often than y, on the discordant tasks."""
    n10 = int(np.sum(x & ~y)); n01 = int(np.sum(~x & y)); n = n10 + n01
    p = sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0
    return n10, n01, p


def paired(x, y, rng):
    m, lo, hi = boot(x.astype(float) - y.astype(float), rng)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def behaviour(Rs):
    runs = [r for R in Rs for r in R["runs"]]
    by, conflict = {}, []
    for r in runs:                                                      # resumed shards: prefer complete records
        k = (r["tid"], r["cond"]); o = by.get(k)
        if o is None or (not o["complete"] and r["complete"]):
            by[k] = r
        elif o["complete"] and r["complete"] and (o["valid"], o["goal_met"]) != (r["valid"], r["goal_met"]):
            conflict.append(k)
    if conflict:
        print(f"  B1/B2: INVALID (conflicting complete duplicates {conflict[:5]})"); VERD["B1"] = VERD["B2"] = "INVALID"; return
    tids = [b["tid"] for b in B]
    rng = np.random.default_rng(3)
    checks = [R.get("check_ok") for R in Rs]
    missing = [(t, c) for t in tids for c in CONDS if (t, c) not in by or not by[(t, c)]["complete"]]
    print(f"\n== behaviour: {len(by)} runs of {len(tids) * len(CONDS)}; generation checks {checks}; versions "
          f"{[R.get('versions') for R in Rs]}")
    if missing or not all(checks):
        print(f"  B1/B2: INVALID ({len(missing)} runs missing or cut by the deadline; checks {checks})")
        VERD["B1"] = VERD["B2"] = "INVALID"; return
    V = {c: np.array([by[(t, c)]["valid"] for t in tids]) for c in CONDS}
    G = {c: np.array([by[(t, c)]["goal_met"] for t in tids]) for c in CONDS}
    Fa = {c: np.array([by[(t, c)]["fact_applied"] for t in tids]) for c in CONDS}
    dom = np.array([b["dom"] for b in B])
    print("  done (goal met and fact applied) / goal met / fact applied, of 50:")
    print("    " + "  ".join(f"{c} {int(V[c].sum())}/{int(G[c].sum())}/{int(Fa[c].sum())}" for c in CONDS))
    for h in KINDS:
        print(f"    {NAMES[h]:11s} done: " + "  ".join(f"{c} {int(V[c][dom == h].sum())}" for c in CONDS))
    for c in CONDS:
        st = {}
        for t in tids:
            st[by[(t, c)]["stop"]] = st.get(by[(t, c)]["stop"], 0) + 1
        print(f"    {c}: mean commands {np.mean([by[(t, c)]['n_calls'] for t in tids]):.1f}, mean tokens "
              f"{np.mean([by[(t, c)]['tokens'] for t in tids]):.0f}, malformed calls {sum(by[(t, c)]['malformed'] for t in tids)}, stops {st}")
    for c in ("abl_req", "abl_irr", "abl_size", "abl_rand"):
        line = []
        for l in LAY:
            pre_ = [by[(t, c)]["removed"].get(str(l), {}).get("prefix", [0, 0]) for t in tids]
            con_ = [by[(t, c)]["removed"].get(str(l), {}).get("cont", [0, 0]) for t in tids]
            rp = np.sqrt(sum(a for a, _ in pre_) / max(1, sum(b for _, b in pre_))); rc = np.sqrt(sum(a for a, _ in con_) / max(1, sum(b for _, b in con_)))
            line.append(f"L{l} {rp:.1f}/{rc:.1f}")
        print(f"  removed amount (RMS per position, prefix/continuation), {c}: " + " ".join(line))
    if G["clean"].sum() < 15:
        print(f"  behaviour floor not met (clean goal met {int(G['clean'].sum())}/50 < 15)")
        VERD["B1"] = VERD["B2"] = "INDETERMINATE (the model rarely reaches the goal even untouched)"
    else:
        t1 = sign_test(G["irr_mask"], G["req_mask"]); t2 = sign_test(G["clean"], G["req_mask"])
        VERD["B1"] = "PASS" if t1[2] <= 0.05 else "NOT SHOWN"
        print(f"  B1 VERDICT: {VERD['B1']} (goal met: request hidden {int(G['req_mask'].sum())}, remark hidden {int(G['irr_mask'].sum())}; "
              f"{t1[0]}-{t1[1]} p {t1[2]:.4f}, diff {paired(G['irr_mask'], G['req_mask'], rng)}; reported: nothing hidden "
              f"{int(G['clean'].sum())}, {t2[0]}-{t2[1]} p {t2[2]:.4f})")
        u = [sign_test(G[c], G["abl_req"]) for c in ("abl_irr", "abl_size", "clean")]
        VERD["B2"] = "PASS" if u[0][2] <= 0.05 and u[1][2] <= 0.05 else "NOT SHOWN"
        print(f"  B2 VERDICT: {VERD['B2']} (goal met: request directions removed {int(G['abl_req'].sum())}; irrelevant directions "
              f"{int(G['abl_irr'].sum())} {u[0][0]}-{u[0][1]} p {u[0][2]:.4f}; same amount, random direction {int(G['abl_size'].sum())} "
              f"{u[1][0]}-{u[1][1]} p {u[1][2]:.4f}; diff vs size-matched {paired(G['abl_size'], G['abl_req'], rng)}; reported: "
              f"nothing removed {int(G['clean'].sum())} {u[2][0]}-{u[2][1]} p {u[2][2]:.4f}; random subspace {int(G['abl_rand'].sum())})")
        d1 = sign_test(V["irr_mask"], V["req_mask"]); d2 = sign_test(V["abl_size"], V["abl_req"])
        print(f"  (done = goal met and fact applied: request vs remark hidden {d1[0]}-{d1[1]} p {d1[2]:.4f}; request directions "
              f"vs size-matched {d2[0]}-{d2[1]} p {d2[2]:.4f})")
    pr = np.array([by[(t, c)]["proj18"] for t in tids for c in CONDS]); vv = np.array([by[(t, c)]["valid"] for t in tids for c in CONDS], float)
    if vv.std() > 0 and np.isfinite(pr).all():
        print(f"  predicts behaviour (characterization): branch-point projection on U_R vs done, all runs r "
              f"{np.corrcoef(pr, vv)[0, 1]:+.3f}; mean projection when done {pr[vv == 1].mean():.2f}, not done {pr[vv == 0].mean():.2f}")
    print("  mean branch-point projection: " + "  ".join(f"{c} {np.mean([by[(t, c)]['proj18'] for t in tids]):.2f}" for c in CONDS))
    for t in tids[::10]:
        first = lambda r: (r["turns"][0]["calls"][0]["cmd"] if r["turns"] and r["turns"][0].get("calls") else "(no command)")[:55]
        print(f"  {t}: " + " | ".join(f"{c}: {first(by[(t, c)])!r}" for c in ("clean", "req_mask", "abl_req", "abl_size")))


Rs = [json.load(open(d / "goal4.json")) for d in DIRS]
fz = DIRS[0] / "goal4_foot.npz"
if any(R.get("in_hash") != IN_HASH or R.get("b_hash") != B_HASH or R.get("src_hash") != SRC_HASH for R in Rs) or not fz.exists():
    print("OVERALL: INVALID (input hashes do not match or footprints missing)"); sys.exit(0)
Z = np.load(fz)
if "in_hash" not in Z.files or str(Z["in_hash"]) != IN_HASH or "keys" not in Z.files or list(Z["keys"]) != KEYS:
    print("OVERALL: INVALID (footprint file does not match the inputs)"); sys.exit(0)
signal(Z, 18, primary=True)
behaviour(Rs)
for l in LAY:
    if l != 18:
        signal(Z, l)
print("\nBOARD 9 ROW, goal presence (request visible - hidden), 5 real domains:")
print(f"  held-out: S1 {VERD.get('S1', 'INVALID')} (directional consistency) | separable from the needed fact: 'request vs fact' "
      f"(comparison) | own behaviour: B1 {VERD.get('B1', 'INVALID')} (+ branch projection vs done, characterization) | ablation vs "
      f"random and unrelated: B2 {VERD.get('B2', 'INVALID')} | missing: words-only classifier, second model, dissociation from "
      f"goal-met / importance directions")
