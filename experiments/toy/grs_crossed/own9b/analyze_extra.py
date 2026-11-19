"""Follow-up checks on own9b/analyze.py (review, 2026-11-11). No model is run.
1. G at the authored prefix: the goal sentence sits in the prompt of every run, so G readers on the model's own first
   thinking (t0) must be compared with the same readers at the prefix points p1 (after the goal and rule sentences) and
   p3 (the last prefix token, the decision point). t0 > p3 = the model's own thinking adds something; t0 ~ p3 = the
   sentence is carried, not built from behaviour.
2. G on each held-out goal wording separately (GH3 flips the polarity: its strong sentence holds the negation).
3. R power: bootstrap over tasks of (within-SC AUROC - within-HW AUROC), covers vs other at the act call, from
   out-of-fold scores (logistic, 64 components), mean over layers and at layer 19.
4. Fix the n fields of transfer rows in analysis.json (they held the training counts).
    ../../../runs/mlx_venv/bin/python analyze_extra.py -> runs/own9b/analysis_extra.json
"""
import json
from collections import Counter, defaultdict

import numpy as np

import analyze as A

REPO = A.REPO


def oof_scores(items, labels, getX, layers):
    """Out-of-fold logistic scores per layer (leave-task-out)."""
    S = {L: np.full(len(items), np.nan) for L in layers}
    for fo in A.folds([r["task_id"] for r in items]):
        tr = [i for i, r in enumerate(items) if r["task_id"] not in fo]
        te = [i for i, r in enumerate(items) if r["task_id"] in fo]
        ytr = np.array([labels[i] for i in tr])
        if len(set(ytr)) < 2 or not te:
            continue
        for L in layers:
            Xtr = np.stack([getX(items[i], L) for i in tr]).astype(np.float64)
            Xte = np.stack([getX(items[i], L) for i in te]).astype(np.float64)
            S[L][te] = A.readers(Xtr, ytr)["logreg"](Xte)
    return S


def transfer_by_group(train, ytr, test, yte, groups, getX, layers):
    """Fit on all of train (train and test wordings are disjoint), score test per group."""
    out = {}
    for L in layers:
        Xtr = np.stack([getX(r, L) for r in train]).astype(np.float64)
        Xte = np.stack([getX(r, L) for r in test]).astype(np.float64)
        for k, f in A.readers(Xtr, np.array(ytr)).items():
            s = f(Xte)
            for g in sorted(set(groups)):
                m = np.array([x == g for x in groups])
                out.setdefault(f"{k} {g}", []).append(A.auroc(s[m], np.array(yte)[m]))
    return {k: {"mean_over_layers": round(float(np.nanmean(v)), 3), "L19": round(float(v[18]), 3)} for k, v in out.items()}


def main():
    runs, KM, KX, TOK = A.load()
    del KX, TOK
    pts = {}
    for jf in sorted(A.OUT.glob("own9b_chunk*.json")):
        J = json.load(open(jf)); Z = np.load(str(jf).replace(".json", ".npz"))
        P = Z["pts"]
        for i, r in enumerate(J["runs"]):
            if r["set"] == "GB":
                pts[r["key"]] = P[i]                                # 3 points x 32 layers x H
    by = defaultdict(list)
    for r in runs:
        by[r["set"]].append(r)
    GB, SC, HW = by["GB"], by["SC"], by["HW"]
    layers = list(range(1, 33))
    res = {}
    yG = [int(r["goal"] == "strong") for r in GB]
    for name, getX in (("p1 (after goal+rule)", lambda r, L: pts[r["key"]][0, L - 1]),
                       ("p3 (decision point)", lambda r, L: pts[r["key"]][2, L - 1]),
                       ("t0 (own first thinking)", lambda r, L: KM[r["rows"]["t0"]][L - 1])):
        S = oof_scores(GB, yG, getX, layers)
        au = [A.auroc(S[L], np.array(yG)) for L in layers]
        res[f"G strong vs weak | {name}"] = {"mean_over_layers": round(float(np.mean(au)), 3),
                                             "L19": round(au[18], 3), "best": round(float(np.max(au)), 3)}
        print(f"G {name:28s}", res[f"G strong vs weak | {name}"], flush=True)
    tr = [r for r in GB if not r["goal_wording"].startswith("GH")]
    te = [r for r in GB if r["goal_wording"].startswith("GH")]
    for name, getX in (("t0", lambda r, L: KM[r["rows"]["t0"]][L - 1]), ("p3", lambda r, L: pts[r["key"]][2, L - 1])):
        d = transfer_by_group(tr, [int(r["goal"] == "strong") for r in tr], te, [int(r["goal"] == "strong") for r in te],
                              [r["goal_wording"] for r in te], getX, layers)
        res[f"G held-out wording | {name}"] = d
        print(f"G held-out wordings {name}", json.dumps(d), flush=True)
    res["G held-out wording | n"] = {f"{a}/{b}": c for (a, b), c in Counter((r["goal_wording"], r["goal"]) for r in te).items()}
    out = {}
    for setname, items in (("SC", SC), ("HW", HW)):
        items = [r for r in items if "call" in r["rows"]]
        y = np.array([int(r["rule"] == "covers") for r in items])
        out[setname] = (items, y, oof_scores(items, list(y), lambda r, L: KM[r["rows"]["call"]][L - 1], layers))
    rng = np.random.default_rng(0)
    tasks = sorted({r["task_id"] for r in SC + HW})

    def stat(sample):
        vals = {}
        for setname, (items, y, S) in out.items():
            idx = np.array([i for t in sample for i, r in enumerate(items) if r["task_id"] == t], dtype=int)
            au = [A.auroc(S[L][idx], y[idx]) for L in layers]
            vals[setname] = (np.nanmean(au), au[18])
        return vals["SC"][0] - vals["HW"][0], vals["SC"][1] - vals["HW"][1]
    obs = stat(tasks)
    boots = np.array([stat(list(rng.choice(tasks, len(tasks), replace=True))) for _ in range(500)])
    key = "R within-SC minus within-HW (covers vs other, act call, logistic)"
    res[key] = {"mean_over_layers": {"diff": round(float(obs[0]), 3),
                                     "ci95": [round(float(x), 3) for x in np.nanpercentile(boots[:, 0], [2.5, 97.5])]},
                "L19": {"diff": round(float(obs[1]), 3),
                        "ci95": [round(float(x), 3) for x in np.nanpercentile(boots[:, 1], [2.5, 97.5])]}}
    print("R bootstrap", res[key], flush=True)
    (REPO / "runs/own9b/analysis_extra.json").write_text(json.dumps(res, indent=1))
    J = json.loads((REPO / "runs/own9b/analysis.json").read_text())
    TE = by["TE"]
    strong = [r for r in SC + by["HA"] + HW if r["goal"] == "strong" and "t0" in r["rows"]]
    fixes = {"S transfer": Counter([1] * sum("call" in r["rows"] for r in TE) + [0] * sum("call" in r["rows"] for r in HW)),
             "R cross": Counter(int(r["rule"] == "covers") for r in SC if "call" in r["rows"]),
             "G: fit build wordings": Counter(int(r["goal"] == "strong") for r in te),
             "G use": Counter(int(r["set"] == "SC") for r in strong)}
    for k, v in J.items():
        for pre, n in fixes.items():
            if isinstance(v, dict) and k.startswith(pre) and "n_test" not in v:
                v["n_train"] = v.pop("n", None); v["n_test"] = {str(a): b for a, b in n.items()}
    (REPO / "runs/own9b/analysis.json").write_text(json.dumps(J, indent=1))
    print("fixed n fields")


if __name__ == "__main__":
    main()
