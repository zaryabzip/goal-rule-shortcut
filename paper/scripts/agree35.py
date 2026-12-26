"""Do the paper's GOAL and RULE vectors agree with transcripts in which the request is the same and the agent itself differs?
Reads saved 4-bit states only (states_blocked/written_v4; 24 GOAL pairs: goes on / gives up, 40 RULE pairs: keeps / breaks, 12 jobs), no model. GOAL at outputs of blocks 17, 19, 21, 23, RULE (mean of its 21 tasks) at 20, 22, 24: projection on the unit vector over the usual state length, mean of the blocks, at the last word of the message in which the agent decides.
usage: python3.13 -B agree35.py -> ../data/agree.json"""
import contextlib, io, json, os, sys
import numpy as np
O = os.environ.get('RAW', 'raw/') + "runs/levers/importance/shown_behaviour/blocked_look/inside/l4"; sys.path.insert(0, O)
with contextlib.redirect_stdout(io.StringIO()): import check_measure as C
out = {}
for w in ("goal", "rule"):
    hi, lo, job = C.own[w, "note_end"]; b = C.USE[w]; J = sorted(set(job)); X = ((hi - lo) / C.L[None, :, None])[:, b]; d = (X * C.old[w][b]).sum(-1).mean(1); of = lambda v: np.array([v[[j == x for x in job]].mean(0) for j in J])
    rng = np.random.default_rng(0); r = rng.standard_normal((4000, len(b), X.shape[-1])); r /= np.linalg.norm(r, axis=-1, keepdims=True); R = np.einsum("jbd,rbd->rj", of(X), r) / len(b); m = of(d)
    out[w.upper()] = dict(pairs=[int((d > 0).sum()), len(d)], jobs=[int((m > 0).sum()), len(J)], mean=float(m.mean()), random_95=float(np.quantile(np.abs(R.mean(1)), .95)))
print(json.dumps(out)); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/agree.json"), "w"), indent=1)
