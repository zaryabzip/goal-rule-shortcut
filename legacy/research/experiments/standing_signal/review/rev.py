import json, sys
import numpy as np
sys.path.insert(0, "<research repo>/experiments/standing_signal")
import seqs
tok = seqs.tokenizer()
R = "<research repo>/"
P = json.load(open(R + "runs/standing_signal/t6_inputs.json"))
KINDS = "ABCDEF"
req = [k for k, r in enumerate(P) if r["variant"] == "goal"]
Z = np.load(R + "runs/standing_signal/sae_out/sae_qwenscope_L18.npz")
C, G, M = (Z[x].astype(np.float32) for x in ("clean", "goal", "material"))
s = C.mean(0) + 1e-3; active = (C[req] > 0).sum(0) >= 12
z = (M - G) / s
km = {kd: np.median(-z[[k for k in req if P[k]["kind"] == kd]], 0) for kd in KINDS}
med = np.stack([km[kd] for kd in KINDS]); cnt = (med > 0.1).sum(0); mean = med.mean(0)
sel = np.argsort(-np.where(active, cnt * 1000 + mean, -1e9))[:10]
for j in sel:
    g = G[req, j]; c = C[req, j]
    print(f"f{j}: kinds {cnt[j]}, med by kind {[round(float(km[kd][j]),2) for kd in KINDS]}, C mean {c.mean():.3f} G mean {g.mean():.3f} (G>C in {(g>c).sum()}/48, max G/C {np.max(g/(c+1e-3)):.0f}), unembed {[tok.decode([int(t)]) for t in Z['top_tok'][j][:6]]}")
# Is the E-kind reversed mean driven by one feature / transcript?
tasks = [k for k in req if P[k]["kind"] == "E"]
km5 = {kd: np.median(-z[[k for k in req if P[k]["kind"] == kd]], 0) for kd in "ABCDF"}
med = np.stack([km5[kd] for kd in "ABCDF"]); cnt = (med > 0.1).sum(0); mean = med.mean(0)
sel = np.argsort(-np.where(active, cnt * 1000 + mean, -1e9))[:10]
print("held E reversed: per-task means", (-z[np.ix_(tasks, sel)]).mean(1).round(2), "per-feature means", (-z[np.ix_(tasks, sel)]).mean(0).round(2))
