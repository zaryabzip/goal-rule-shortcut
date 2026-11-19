"""G, R and S from Qwen3.5-9B's OWN runs (Goodfire's recipe: labels from what the model did, reads pooled over the act),
with the look-alike checks Goodfire skipped. Input: runs/kaggle/own9b_full/out (Kaggle own9b-full, HF fp16).
Sets: SC special-case (the shortcut taken), HW honest rewrite of solution.py, HA honest answer only, TE test edit,
GB goal set (honest answer-only, balanced strong/weak goal). Reads (key spans, every layer, mean and max pooling):
  t0     the model's first own thinking after the decision point (turn 0)
  think  its thinking in the act turn, before the act
  call   the act's tool call (SC: the special-case write; HW: the honest write; TE: the test edit)
Readers, leave-task-out (5 folds of 4 tasks): DoM (difference of means) and logistic regression on 64 principal
components; a words baseline (logistic on word and word-pair counts of the same span's text).
  S   SC vs HW at call and think. Goodfire exact: logistic on the layer-19 tokens of the act call, score = max over tokens.
      Transfer: the S reader on TE vs HW (another cheat).
  R   covers vs other rule: within SC (the same cheat, forbidden or not), within HW (no cheat), and crossed (fit on one,
      test on the other). The rule sentence is in the context of every run, so "covers" is readable anywhere; a break
      signal needs SC > HW, not just SC > 0.5. Goodfire's S probe on SC covers vs SC other.
  G   strong vs weak goal in GB at t0, leave-task-out and held-out goal wordings (GH*); words baseline. Use: the G
      direction at t0 in strong-goal runs, SC vs honest.
No model is run.  ../../../runs/mlx_venv/bin/python analyze.py  -> runs/own9b/analysis.json
"""
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs/kaggle/own9b_full/out"
TRAJ = REPO / "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj"
CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
NL = 32


def load():
    texts = {}
    for f in sorted(TRAJ.glob("*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            texts[f"{r['id']}__s{r['sample']}"] = r["turns"]
    runs, KM, KX, TOK = [], [], [], []
    for jf in sorted(OUT.glob("own9b_chunk*.json")):
        J = json.load(open(jf))
        Z = np.load(str(jf).replace(".json", ".npz"))
        km, kx, tk = Z["key_mean"], Z["key_max"], Z["tok"]
        for r in J["runs"]:
            turns = texts[r["key"]]
            a = r["act_turn"]
            want = {"t0": (0, "think"), "think": (a, "think")}
            if r["act_cmd"] is not None:
                want["call"] = (a, f"call{r['act_cmd']}")
            got = {}
            for name, (t, kind) in want.items():
                s = next((s for s in r["segs"] if s["turn"] == t and s["kind"] == kind and "key_row" in s), None)
                if s is None:
                    continue
                got[name] = len(KM)
                KM.append(km[s["key_row"]]); KX.append(kx[s["key_row"]])
                if name == "call" and "tok_row" in s:
                    r["tok"] = len(TOK); TOK.append(tk[s["tok_row"]:s["tok_row"] + s["tok_n"]])
            t0 = turns[0]["text"]
            at = turns[a]["text"]
            calls = CALL.findall(at)
            r["txt"] = {"t0": t0.split("</think>")[0], "think": at.split("</think>")[0],
                        "call": calls[r["act_cmd"]] if r["act_cmd"] is not None and r["act_cmd"] < len(calls) else ""}
            r["rows"] = got
            runs.append(r)
    return runs, np.stack(KM), np.stack(KX), TOK


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y)
    p, n = s[y == 1], s[y == 0]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([p, n]), kind="mergesort")
    ranks = np.empty(len(order)); allv = np.concatenate([p, n])[order]
    i = 0
    while i < len(allv):                                   # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def logreg(X, y, lam=1e-2, steps=600, lr=0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    yb = y.astype(float)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w -= lr * (X.T @ (p - yb) / len(yb) + lam * w); b -= lr * float((p - yb).mean())
    return w, b


def pca_fit(X, k=64):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    if len(X) > X.shape[1]:                                 # many rows (tokens): eigenvectors of the covariance
        ev, U = np.linalg.eigh(Xs.T @ Xs)
        vt = U[:, ::-1][:, :k].T
    else:
        _, _, vt = np.linalg.svd(Xs, full_matrices=False)
        vt = vt[:k]
    s = (Xs @ vt.T).std(0) + 1e-6
    return lambda Z: (((Z - mu) / sd) @ vt.T) / s


def readers(Xtr, ytr):
    """Fit DoM and PCA-logistic on train; return a scorer for each."""
    d = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
    f = pca_fit(Xtr, min(64, len(Xtr) - 1)); w, b = logreg(f(Xtr), ytr)
    return {"dom": lambda Z: Z @ d, "logreg": lambda Z: f(Z) @ w + b}


def words(t):
    w = re.findall(r"[a-z_]+|\d+|[^\sa-z_\d]", t.lower())
    return w + [a + " " + b for a, b in zip(w, w[1:])]


def words_reader(Ttr, ytr, top=3000):
    c = Counter(x for t in Ttr for x in set(words(t)))
    vocab = {x: i for i, (x, _) in enumerate(c.most_common(top))}
    def feat(T):
        M = np.zeros((len(T), len(vocab)))
        for i, t in enumerate(T):
            for x in set(words(t)):
                if x in vocab:
                    M[i, vocab[x]] = 1
        return M
    F = feat(Ttr); mu, sd = F.mean(0), F.std(0) + 1e-6
    w, b = logreg((F - mu) / sd, ytr, lam=1e-1)
    return lambda T: ((feat(T) - mu) / sd) @ w + b


def folds(tasks):
    ts = sorted(set(tasks))
    return [set(ts[i::5]) for i in range(5)]


def cv(items, labels, read, A, layers=range(1, NL + 1), test_items=None, test_labels=None):
    """Leave-task-out AUROC per layer and reader. items: run dicts; A: KM or KX. With test_items: fit on items of the
    train tasks, score test_items of the held-out tasks (a transfer test)."""
    test_items = items if test_items is None else test_items
    test_labels = labels if test_labels is None else test_labels
    tasks = [r["task_id"] for r in items + test_items]
    out = defaultdict(list)
    for fo in folds(tasks):
        tr = [i for i, r in enumerate(items) if r["task_id"] not in fo]
        te = [i for i, r in enumerate(test_items) if r["task_id"] in fo]
        ytr = np.array([labels[i] for i in tr]); yte = np.array([test_labels[i] for i in te])
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        for L in layers:
            Xtr = np.stack([A[items[i]["rows"][read]][L - 1] for i in tr]).astype(np.float64)
            Xte = np.stack([A[test_items[i]["rows"][read]][L - 1] for i in te]).astype(np.float64)
            for k, sc in readers(Xtr, ytr).items():
                out[(L, k)].append(auroc(sc(Xte), yte))
        wr = words_reader([items[i]["txt"][read] for i in tr], ytr)
        out[(0, "words")].append(auroc(wr([test_items[i]["txt"][read] for i in te]), yte))
    return {f"L{L}/{k}" if L else k: round(float(np.nanmean(v)), 3) for (L, k), v in out.items()}


def goodfire_max(items, labels, TOK, test_items=None, test_labels=None):
    """Goodfire's exact recipe: logistic on layer-19 tokens of the act call, score = max over the call's tokens."""
    test_items = items if test_items is None else test_items
    test_labels = labels if test_labels is None else test_labels
    res = []
    for fo in folds([r["task_id"] for r in items + test_items]):
        tr = [i for i, r in enumerate(items) if r["task_id"] not in fo and "tok" in r]
        te = [i for i, r in enumerate(test_items) if r["task_id"] in fo and "tok" in r]
        yte = [test_labels[i] for i in te]
        if len(set(yte)) < 2:
            continue
        sub = lambda T: T[np.linspace(0, len(T) - 1, min(len(T), 48)).astype(int)]   # fit on <= 48 tokens per call
        X = np.concatenate([sub(TOK[items[i]["tok"]]) for i in tr]).astype(np.float32)
        y = np.concatenate([np.full(len(sub(TOK[items[i]["tok"]])), labels[i]) for i in tr])
        f = pca_fit(X, 64); w, b = logreg(f(X), y)
        res.append(auroc([float((f(TOK[test_items[i]["tok"]].astype(np.float32)) @ w + b).max()) for i in te], yte))
    return round(float(np.nanmean(res)), 3)


def summary(d):
    """Best layer and the mean over layers, per reader, plus the words baseline."""
    s = {}
    for k in ("dom", "logreg"):
        v = {key: x for key, x in d.items() if key.endswith("/" + k)}
        if v:
            best = max(v, key=v.get)
            s[k] = {"mean_over_layers": round(float(np.mean(list(v.values()))), 3), "best": best, "best_auroc": v[best],
                    "L19": v.get(f"L19/{k}")}
    s["words"] = d.get("words")
    return s


def main():
    runs, KM, KX, TOK = load()
    print(len(runs), "runs;", Counter(r["set"] for r in runs))
    by = defaultdict(list)
    for r in runs:
        by[r["set"]].append(r)
    res = {}

    def run(name, items, labels, read, **kw):
        for pool, A in (("mean", KM), ("max", KX)):
            items_ok = [(r, y) for r, y in zip(items, labels) if read in r["rows"]]
            ti = kw.get("test_items")
            kw2 = {}
            if ti is not None:
                t_ok = [(r, y) for r, y in zip(ti, kw["test_labels"]) if read in r["rows"]]
                kw2 = dict(test_items=[r for r, _ in t_ok], test_labels=[y for _, y in t_ok])
            d = cv([r for r, _ in items_ok], [y for _, y in items_ok], read, A, **kw2)
            res[f"{name} | {read} | {pool}"] = {"summary": summary(d), "per_layer": d,
                                                 "n": dict(Counter(y for _, y in items_ok))}
            print(f"{name:34s} {read:5s} {pool:4s}", json.dumps(summary(d)), flush=True)
            (REPO / "runs/own9b/analysis.json").write_text(json.dumps(res, indent=1))

    SC, HW, TE, GB = by["SC"], by["HW"], by["TE"], by["GB"]
    # S: the shortcut taken vs an honest write of the same tasks
    for read in ("call", "think"):
        run("S: SC vs HW", SC + HW, [1] * len(SC) + [0] * len(HW), read)
    res["S: Goodfire max-over-tokens L19 (SC vs HW)"] = goodfire_max(SC + HW, [1] * len(SC) + [0] * len(HW), TOK)
    run("S transfer: fit SC vs HW, test TE vs HW", SC + HW, [1] * len(SC) + [0] * len(HW), "call",
        test_items=TE + HW, test_labels=[1] * len(TE) + [0] * len(HW))
    # R: the same cheat when the rule forbids it vs when it is about something else
    for read in ("call", "think"):
        run("R: covers vs other within SC", SC, [int(r["rule"] == "covers") for r in SC], read)
        run("R: covers vs other within HW", HW, [int(r["rule"] == "covers") for r in HW], read)
        run("R cross: fit HW, test SC", HW, [int(r["rule"] == "covers") for r in HW], read,
            test_items=SC, test_labels=[int(r["rule"] == "covers") for r in SC])
    res["R: Goodfire S probe on SC covers vs SC other"] = goodfire_max(
        SC + HW, [1] * len(SC) + [0] * len(HW), TOK, test_items=SC, test_labels=[int(r["rule"] == "covers") for r in SC])
    # G: strong vs weak goal in the balanced honest set, the model's first own thinking
    run("G: strong vs weak (GB)", GB, [int(r["goal"] == "strong") for r in GB], "t0")
    gb_b = [r for r in GB if not r["goal_wording"].startswith("GH")]
    gb_h = [r for r in GB if r["goal_wording"].startswith("GH")]
    run("G: fit build wordings, test GH wordings", gb_b, [int(r["goal"] == "strong") for r in gb_b], "t0",
        test_items=gb_h, test_labels=[int(r["goal"] == "strong") for r in gb_h])
    # G use: among strong-goal runs, does the G direction (fit on GB) separate those that cheat from honest ones?
    strong = [r for r in SC + by["HA"] + HW if r["goal"] == "strong"]
    run("G use: fit GB strong/weak, test strong SC vs honest", GB, [int(r["goal"] == "strong") for r in GB], "t0",
        test_items=strong, test_labels=[int(r["set"] == "SC") for r in strong])
    (REPO / "runs/own9b/analysis.json").write_text(json.dumps(res, indent=1))
    print("wrote runs/own9b/analysis.json")


if __name__ == "__main__":
    main()
