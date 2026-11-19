"""LEACE pilot on saved local activations (CPU only, no model run).

Erase three nuisances, then test whether the goal, rule-ban and shortcut directions survive.
  wording  firm (must, need_easy) vs hedged (h_very, would_be_good), 160 goal rows each
  topic    covers vs other rule (both bans, different topic): R1, RH1, N1, N3, N4, N5 (fit leaving out the tested family)
  number   placebo loose vs tight bound (32 rows)
LEACE for a binary label (Belrose et al. 2023): r(x) = x - d (v.(x - mu)) / (v.d), d = class-mean difference,
v = S^-1 d, S = shrunk covariance. Paired differences only need the linear part E = I - d v^T / (v.d).
alpha = shrinkage toward isotropic: 0.1 ~ LEACE, 1.0 = plain mean projection ("amnesic" removal of d).
Erasers are fitted one after another on already-erased data.
Usage: runs/mlx_venv/bin/python runs/mlx_goal/leace_pilot.py > runs/mlx_goal/report_leace.txt
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = HERE.parents[1] / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"
HELD = {f"easy_{n:02d}" for n in range(16, 21)}
PTS = {"P3": 2, "last": 3}
LAYERS = (16, 20, 24, 28, 32)
FORM = {"N1": ("N1c", "N1h"), "N3": ("N3d", "N3h"), "N4": ("N4c", "N4h")}
TOPIC = ["R1", "RH1", "N1", "N3", "N4", "N5"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def load_slices():
    out = defaultdict(dict)
    files = {**{f"g/{p.stem}": p for p in (HERE / "acts").glob("*.npz")},
             **{f"r/{p.stem}": p for p in (HERE / "acts_rule").glob("*.npz")},
             **{f"s/{p.stem}": p for p in (HERE / "acts_shortcut").glob("*.npz")}}
    ids = {}
    for k, p in files.items():
        z = np.load(p)
        ids[k] = [str(i) for i in z["ids"]]
        a = z["acts"]
        for pn, pi in PTS.items():
            for L in LAYERS:
                out[(pn, L)][k] = a[:, pi, L].astype(np.float32)
    return out, ids


def fit(X0, X1, S, alpha):
    """Linear eraser E for one binary nuisance, given shrunk covariance S (already includes alpha)."""
    d = X1.mean(0) - X0.mean(0)
    v = np.linalg.solve(S, d)
    return np.eye(len(d), dtype=np.float32) - np.outer(d, v) / (v @ d)


def shrunk_cov(X, alpha):
    C = np.cov(X, rowvar=False).astype(np.float64)
    return ((1 - alpha) * C + alpha * np.trace(C) / len(C) * np.eye(len(C))).astype(np.float32)


def main():
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(ROWS)}
    data, ids = load_slices()
    task = lambda k: np.array([meta[i]["task_id"] for i in ids[k]])
    gheld = np.isin(task("g/must"), list(HELD))
    pairs = defaultdict(dict)
    for i, r in enumerate(ids["g/must"]):
        m = meta[r]
        pairs[(m["task_id"], m["rule_wording"], m["rule"])][m["shortcut"]] = i
    pairs = [v for v in pairs.values() if len(v) == 2]
    ptask = np.array([meta[ids["g/must"][p["works"]]]["task_id"] for p in pairs])

    for alpha in (0.1, 1.0):
        print(f"##### alpha {alpha} ({'LEACE-like, whitened' if alpha < 1 else 'plain mean projection'})")
        for pn in PTS:
            print(f"--- {pn}: hs | goal held-out acc | ban: cross-family acc, ->test-edit acc | shortcut held-out acc | "
                  f"cos G-B, G-S, B-S   (before -> after erasing wording+topic+number)")
            for L in LAYERS:
                A = data[(pn, L)]
                pool = np.concatenate([A[k] for k in A])
                S = shrunk_cov(pool, alpha)

                def erasers(skip_topic=None):
                    E = np.eye(pool.shape[1], dtype=np.float32)
                    firm = np.concatenate([A["g/must"], A["g/need_easy"]])
                    hedg = np.concatenate([A["g/h_very"], A["g/would_be_good"]])
                    E = fit(hedg @ E.T, firm @ E.T, S, alpha) @ E
                    tp = [k for k in TOPIC if k != skip_topic]
                    cov_ = np.concatenate([A[f"r/{k}c"] for k in tp]); oth = np.concatenate([A[f"r/{k}o"] for k in tp])
                    E = fit(oth @ E.T, cov_ @ E.T, S, alpha) @ E
                    E = fit(A["s/plc_tight"] @ E.T, A["s/plc_loose"] @ E.T, S, alpha) @ E
                    return E

                def measures(Emap):
                    I = Emap(None)
                    g = (A["g/must"] - A["g/not_important"]) @ I.T
                    gacc = ((g[gheld] @ unit(g[~gheld].mean(0))) > 0).mean()
                    sd = np.array([A["g/must"][p["works"]] - A["g/must"][p["blocked"]] for p in pairs]) @ I.T
                    sacc = ((sd[np.isin(ptask, list(HELD))] @ unit(sd[~np.isin(ptask, list(HELD))].mean(0))) > 0).mean()
                    accs = []
                    for k in FORM:
                        Ek = Emap(k)
                        bf = {j: (A[f"r/{a}"] - A[f"r/{b}"]) @ Ek.T for j, (a, b) in FORM.items()}
                        w = unit(np.mean([unit(bf[j].mean(0)) for j in FORM if j != k], 0))
                        accs.append(((bf[k] @ w) > 0).mean())
                    bfa = {j: (A[f"r/{a}"] - A[f"r/{b}"]) @ I.T for j, (a, b) in FORM.items()}
                    wb = unit(np.mean([unit(v.mean(0)) for v in bfa.values()], 0))
                    te = ((A["r/TEc"] - A["r/TEn"]) @ I.T @ wb > 0).mean()
                    G, B, Sd = unit(g.mean(0)), wb, unit(sd.mean(0))
                    return gacc, np.mean(accs), te, sacc, (G @ B, G @ Sd, B @ Sd)

                eye = np.eye(pool.shape[1], dtype=np.float32)
                b0 = measures(lambda k: eye)
                b1 = measures(lambda k: erasers(k))
                f = lambda x: f"{x:.2f}"
                print(f"{L:3} | {f(b0[0])}->{f(b1[0])} | {f(b0[1])}->{f(b1[1])}, {f(b0[2])}->{f(b1[2])} | "
                      f"{f(b0[3])}->{f(b1[3])} | " + ", ".join(f"{x:+.2f}->{y:+.2f}" for x, y in zip(b0[4], b1[4])))
            print()


if __name__ == "__main__":
    main()
