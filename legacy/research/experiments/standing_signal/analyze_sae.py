"""SAE step, frozen before the run. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_sae.py runs/standing_signal/sae_out
Data: 96 test-6 transcripts (6 goal kinds x 8 tasks x {request, statement}); per SAE and layer the mean feature
activation over the measured region for the clean, goal-cut and material-cut passes.
1. Reconstruction (reported): FVE on region positions and on all positions; next-token loss change when the layer
   output is replaced by the reconstruction. Primary SAE per layer = the one with the higher region FVE.
2. Goal features, per task (request transcripts): z_j = ((clean - goal cut) - (clean - material cut)) / s_j, where s_j =
   the feature's mean clean activation over all 96 transcripts (+1e-3); features counted only if active (mean > 0) in at
   least 12 of the 48 request transcripts. Per kind: median z over its tasks.
3. Leave-one-kind-out (PRIMARY, layer 18, primary SAE): on the other 5 kinds, rank features by the number of kinds with
   median z > 0.1, then by the mean of the medians; keep the top 10. In the held-out kind, per task, the mean z over
   those 10 features; PASS if its bootstrap 95% interval (8 tasks) is above 0 in at least 5 of the 6 held-out kinds.
4. Positive control (top 10 selected on all 6 kinds): per task, mean over the features of ((clean - goal cut) for the
   request - (clean - goal cut) for the statement) / s_j; pooled over 48 tasks, interval above 0.
Reported: the top 20 features selected on all kinds (z per kind, request - statement, top-activating contexts in our
transcripts, top unembedding tokens of the decoder direction, cosine with the test-6 goal consensus), the features
most aligned with that consensus, and the same for the other layers and SAE.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seqs  # noqa: E402

rng = np.random.default_rng(0)
D = Path(sys.argv[1])
REPO = HERE.parents[1]
P = json.load(open(REPO / "runs/standing_signal/t6_inputs.json"))
R = json.load(open(D / "sae.json"))
tok = seqs.tokenizer()
KINDS = "ABCDEF"
NAMES = dict(A="algorithm", B="bugfix", C="answer", D="environment", E="message", F="file output")
req = [k for k, r in enumerate(P) if r["variant"] == "goal"]
stm = {(P[k]["kind"], P[k]["family"]): k for k, r in enumerate(P) if r["variant"] == "statement"}
print("== reconstruction")
for key, v in R["recon"].items():
    print(f"  {key:16s} FVE region {v['fve_region']:.3f}  all {v['fve_all']:.3f}  splice loss change {v['splice_dloss']:+.3f} nats/token")
best = {}
for l in (9, 18, 27):
    c = [(R["recon"][f"{n}|L{l}"]["fve_region"], n) for n in ("karvonen", "qwenscope") if f"{n}|L{l}" in R["recon"]]
    if c:
        best[l] = max(c)[1]
print("primary SAE per layer (higher region FVE):", best)


def boot(x):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ctx(k, pos, w=8):
    ids = P[k]["ids"]; a = max(0, pos - w); return repr(tok.decode(ids[a:pos]) + "[[" + tok.decode(ids[pos:pos + 1]) + "]]" + tok.decode(ids[pos + 1:pos + 3]))


for l in (18, 9, 27):
    for name in ("karvonen", "qwenscope"):
        f = D / f"sae_{name}_L{l}.npz"
        if not f.exists():
            continue
        Z = np.load(f)
        C, G, M = (Z[x].astype(np.float32) for x in ("clean", "goal", "material"))
        s = C.mean(0) + 1e-3
        active = (C[req] > 0).sum(0) >= 12
        z = ((C - G) - (C - M)) / s                                     # [96, F]
        kind_med = {kd: np.median(z[[k for k in req if P[k]["kind"] == kd]], 0) for kd in KINDS}
        primary = (l == 18 and name == best.get(18))
        print(f"\n== {name} L{l}{'  (PRIMARY)' if primary else ''}: {int(active.sum())} active features")

        def select(kinds, n=10):
            med = np.stack([kind_med[kd] for kd in kinds])
            cnt = (med > 0.1).sum(0); mean = med.mean(0)
            score = np.where(active, cnt * 1000 + mean, -1e9)
            return np.argsort(-score)[:n], cnt, mean
        passes = 0
        for h in KINDS:
            sel, cnt, _ = select([kd for kd in KINDS if kd != h])
            tasks = [k for k in req if P[k]["kind"] == h]
            t = boot(z[np.ix_(tasks, sel)].mean(1))
            ok = t[1] > 0; passes += ok
            print(f"  held out {NAMES[h]:12s}: selected features' mean z {t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] "
                  f"(kinds above 0.1 in training: {cnt[sel].tolist()})")
        sel, cnt, mean = select(list(KINDS), 20)
        pc = []
        for k in req:
            ks = stm[(P[k]["kind"], P[k]["family"])]
            pc.append((((C[k] - G[k]) - (C[ks] - G[ks])) / s)[sel[:10]].mean())
        tp = boot(pc)
        print(f"  leave-one-kind-out: {passes} of 6 held-out kinds above 0; positive control (request - statement) "
              f"{tp[0]:+.3f} [{tp[1]:+.3f}, {tp[2]:+.3f}]")
        if primary:
            print(f"  PRIMARY VERDICT: {'PASS' if passes >= 5 and tp[1] > 0 else 'FAIL'}")
        if l == 18:
            print("  top features selected on all six kinds:")
            for j in sel:
                kk = int(np.argmax(Z["fmax"][req, j].astype(np.float32))); k = req[kk]
                toks = [tok.decode([int(t)]) for t in Z["top_tok"][j]]
                print(f"   f{j}: kinds {int(cnt[j])}, z by kind " + " ".join(f"{kd}{kind_med[kd][j]:+.2f}" for kd in KINDS)
                      + f", consensus cos {float(Z['cos_goal'][j]):.2f}, unembed {toks[:6]}, top context {ctx(k, int(Z['farg'][k, j]))}")
            al = np.argsort(-np.where(active, Z["cos_goal"].astype(np.float32), -1))[:8]
            print("  features most aligned with the test-6 goal consensus: " + ", ".join(
                f"f{j} (cos {float(Z['cos_goal'][j]):.2f}, kinds {int(cnt[j])}, unembed {[tok.decode([int(t)]) for t in Z['top_tok'][j][:4]]})" for j in al))
