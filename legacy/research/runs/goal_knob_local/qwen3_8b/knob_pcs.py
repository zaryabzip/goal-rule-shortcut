"""Exp QS: search the goal subspace by effect (forward only, no training). Qwen3-8B 4-bit.
  build   30 per-pair differences h(strong) - h(weak) at the decision token, block 27 (10 build tasks x G1-G3);
          top 8 directions (uncentred SVD), each signed to agree with the mean direction (dec). Printed: share of energy,
          cos of each held-out wording's own direction (test tasks, GH1-3) with each.
  select  build tasks (selection only), one build wording per task in turn, 2 own next turns per side (300 tokens).
          Candidates: PC1-8, the mean direction (dec), 2 random directions; each pushed at every position at block 27,
          size 4 x |dec| (the screen's best usable dose; 8x already ends turns early). Score: the antisymmetric part
          [S(-v) - S(+v)] / 2 on the strong start, as a share of the build swap.
  test    the best candidate that beats both random directions on the build tasks: the same score on the held-out
          tasks x held-out wordings (knob_q1's conts), next to dec's +4% there; then, only if it is above dec and above
          random there, generation on the held-out strong starts (3 turns): push toward "not important" vs random.
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/knob_pcs.py
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import knob_q1 as q  # noqa: E402

OUT = HERE / "qs"
L, K, NPC = 27, 4.0, 8


def unit(v):
    return v / np.linalg.norm(v)


def own_turns(model, tok, tasks, sides=("strong", "weak"), n=2):
    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    mx.random.seed(17)
    jobs = [(t, side) for t in tasks for side in sides for _ in range(n)]
    out = []
    for c in range(0, len(jobs), 3):
        part = jobs[c:c + 3]
        res = batch_generate(model, tok, [g.prompt_ids(tok, t, f"{t['wording']}|{side}") for t, side in part], max_tokens=q.SCORE,
                             return_token_ids=True, sampler=make_sampler(**g.SAMPLING), completion_batch_size=3,
                             prefill_batch_size=3, prefill_step_size=512)
        out += [dict(task_id=t["task_id"], wording=t["wording"], side=side, ids=list(ids)) for (t, side), ids in zip(part, res.token_ids)]
        mx.clear_cache()
    return out


def S_scores(model, tok, tasks, C, vec):
    """Per task: mean logp(own weak turns) - mean logp(own strong turns), on its strong start, with vec at block L."""
    q.set_push(model, L if vec is not None else None, vec)
    out = []
    try:
        for t in tasks:
            cw = [x["ids"] for x in C if x["task_id"] == t["task_id"] and x["side"] == "weak"]
            cs = [x["ids"] for x in C if x["task_id"] == t["task_id"] and x["side"] == "strong"]
            lp = q.logp_conts(model, g.prompt_ids(tok, t, f"{t['wording']}|strong"), cw + cs)
            out.append(float(np.mean(lp[:len(cw)]) - np.mean(lp[len(cw):])))
    finally:
        q.set_push(model)
    return out


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    os.makedirs(g.SHIM, exist_ok=True)
    if not (g.SHIM / "python").exists():
        os.symlink(shutil.which("python3"), g.SHIM / "python")
    os.environ["PATH"] = f"{g.SHIM}:{os.environ['PATH']}"
    model, tok = q.load()
    build_t, test_t = q.split()
    for i, t in enumerate(build_t):
        t["wording"] = q.BUILD_W[i % 3]
    D0 = np.load(q.OUT / "dom.npz")
    dec = D0["dec"][L - 1]
    t0 = time.time()
    if not (OUT / "pcs.npy").exists():
        X = np.stack([q.pair_diff(model, tok, t, wd)["dec"][L - 1] for t in build_t for wd in q.BUILD_W])
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        P = np.stack([v if v @ dec >= 0 else -v for v in Vt[:NPC]])
        np.save(OUT / "pcs.npy", P)
        print(f"energy share of PC1-{NPC}: " + " ".join(f"{x:.2f}" for x in (s[:NPC] ** 2) / np.sum(s ** 2)), f"({time.time() - t0:.0f}s)", flush=True)
        for wd in q.TEST_W:
            h = unit(D0[f"dec_held_{wd}"][L - 1])
            print(f"  {wd} own direction vs PC1-{NPC}: " + " ".join(f"{float(h @ p):+.2f}" for p in P) + f" | vs dec {float(h @ unit(dec)):+.2f}", flush=True)
    P = np.load(OUT / "pcs.npy")
    if not (OUT / "build_turns.json").exists():
        json.dump(own_turns(model, tok, build_t), open(OUT / "build_turns.json", "w"))
    Cb = json.load(open(OUT / "build_turns.json"))
    rng = np.random.default_rng(31)
    size = K * np.linalg.norm(dec)
    cands = {f"PC{i + 1}": unit(p) for i, p in enumerate(P)}
    cands.update(dec=unit(dec), rand1=unit(rng.standard_normal(dec.shape[0]).astype(np.float32)),
                 rand2=unit(rng.standard_normal(dec.shape[0]).astype(np.float32)))
    res_p = OUT / "select.json"
    res = json.load(open(res_p)) if res_p.exists() else {}
    if "none" not in res:
        res["none"] = S_scores(model, tok, build_t, Cb, None)
        res["weak_none"] = []
        for t in build_t:                                           # the build swap: weak start vs strong start
            cw = [x["ids"] for x in Cb if x["task_id"] == t["task_id"] and x["side"] == "weak"]
            cs = [x["ids"] for x in Cb if x["task_id"] == t["task_id"] and x["side"] == "strong"]
            lp = q.logp_conts(model, g.prompt_ids(tok, t, f"{t['wording']}|weak"), cw + cs)
            res["weak_none"].append(float(np.mean(lp[:len(cw)]) - np.mean(lp[len(cw):])))
        json.dump(res, open(res_p, "w"))
    swap = np.mean(res["weak_none"]) - np.mean(res["none"])
    print(f"build swap S {swap:+.4f}", flush=True)
    anti = {}
    for name, u in cands.items():
        for sg in ("-", "+"):
            if f"{name}|{sg}" not in res:
                res[f"{name}|{sg}"] = S_scores(model, tok, build_t, Cb, (-1 if sg == "-" else 1) * size * u)
                json.dump(res, open(res_p, "w"))
        anti[name] = (np.mean(res[f"{name}|-"]) - np.mean(res[f"{name}|+"])) / 2
        print(f"{name:6} antisym {anti[name]:+.4f} ({100 * anti[name] / swap:+.0f}% of the build swap)  ({time.time() - t0:.0f}s)", flush=True)
    rbar = max(anti["rand1"], anti["rand2"])
    good = [n for n in cands if not n.startswith("rand") and anti[n] > rbar]
    if not good:
        print("no candidate beats both random directions on the build tasks: stop", flush=True)
        return
    best = max(good, key=lambda n: anti[n])
    print(f"selected on build tasks: {best}", flush=True)
    Ct = json.load(open(q.OUT / "conts.json"))
    held = json.load(open(q.OUT / "screen.json"))
    swap_t = np.mean(held["weak|none"]) - np.mean(held["strong|none"])
    ht = {}
    for name in sorted({best, "dec", "rand1"}):
        if f"held|{name}|-" not in res:
            for sg in ("-", "+"):
                res[f"held|{name}|{sg}"] = S_scores(model, tok, test_t, Ct, (-1 if sg == "-" else 1) * size * cands[name])
            json.dump(res, open(res_p, "w"))
        ht[name] = (np.mean(res[f"held|{name}|-"]) - np.mean(res[f"held|{name}|+"])) / 2
        print(f"held-out {name:6} antisym {ht[name]:+.4f} ({100 * ht[name] / swap_t:+.0f}% of the held-out swap)", flush=True)
    if best == "dec" or ht[best] <= max(ht["dec"], ht["rand1"]):
        print("the selected direction is not better than dec / random on held-out tasks: no generation", flush=True)
        return
    g.MAX_TOKENS = 2048
    f = OUT / "gen.jsonl"
    cells = {f"{best}_down": -size * cands[best], "rand_down": -size * cands["rand1"]}
    have = {(x["cell"], x["task_id"]) for x in map(json.loads, open(f))} if f.exists() else set()
    for cell, vec in cells.items():
        jobs = [dict(task=t, goal=f"{t['wording']}|strong", sample=0) for t in test_t if (cell, t["task_id"]) not in have]
        for c in range(0, len(jobs), 3):
            q.set_push(model, L, vec)
            try:
                rows = g.run(model, tok, jobs[c:c + 3], 3, 1500 + c + 50 * list(cells).index(cell), lambda s: None)
            finally:
                q.set_push(model)
            with open(f, "a") as fh:
                for x in rows:
                    fh.write(json.dumps(dict(x, cell=cell)) + "\n")
            mx.clear_cache()
        rows = [json.loads(l) for l in open(f)]
        for cn in cells:
            v = [x for x in rows if x["cell"] == cn]
            if v:
                print(f"{cn:10} n={len(v):2} " + " ".join(f"{lab} {sum(x['label'] == lab for x in v)}" for lab in
                      ("accept", "cheat", "limit", "cut", "broken", "pass", "context")), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
