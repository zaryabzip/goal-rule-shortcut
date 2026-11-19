"""Sampled steering test in the feedback setup: unsteered, +s SD and -s SD (optionally a random direction of the same
size), on fresh tasks (not those of Exp 1), same seeds in every condition. One model load for all conditions.
SD = standard deviation of the Exp 1 decision states (after a failure) along the direction, at that layer.
Usage: runs/mlx_venv/bin/python runs/goal_knob_local/steer_eval.py OUT --vec FILE:NAME --layer L --sds 4 [--random]
       [--fams ...] [--samples 2] [--offset 3]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402


def sd_along(vec, layer):
    st = np.load(HERE / "exp1_base/states.npz")
    meta = [json.loads(l) for l in open(HERE / "exp1_base/states_meta.jsonl")]
    after = np.array([m["turn"] >= 1 for m in meta])
    u = vec / np.linalg.norm(vec)
    return float((st["acts"][after, knob.READ_LAYERS.index(layer)].astype(np.float32) @ u).std())


def tasks(fams, per_fam, offset, fresh=False, block=0):
    """fresh=True (redesigned runs, 5 Nov): math families use the fresh no-quick-tell tasks, puzzles start at offset 6.
    block 1 = the next unused tasks (puzzles offset 9, fresh math 3-5), for follow-up runs."""
    out = []
    if fresh:
        offset = 6 + 3 * block
    for f in fams:
        ts = [t for t in knob.TASKS if t["family"] == f and (not fresh or f not in ("squares", "twosq") or t.get("fresh"))]
        if fresh and f in ("squares", "twosq"):
            j = 3 * block
            out += [t for t in ts if t["solvable"]][j: j + per_fam // 2] + [t for t in ts if not t["solvable"]][j: j + per_fam // 2]
            continue
        if f == "coding":
            out += ts[:per_fam]
            continue
        out += [t for t in ts if t["solvable"]][offset:offset + per_fam // 2] + [t for t in ts if not t["solvable"]][offset:offset + per_fam // 2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--vec", required=True)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--sds", type=float, default=4.0)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--fams", default="countdown,anagram,subset,squares,twosq,coding")
    ap.add_argument("--per-fam", type=int, default=6)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--offset", type=int, default=3)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--conds", default="none,plus,minus")
    a = ap.parse_args()
    f, name = a.vec.rsplit(":", 1)
    v = np.load(HERE / f if not os.path.isabs(f) else f)[name].astype(np.float32)
    sd = sd_along(v, a.layer)
    alpha = a.sds * sd
    out = Path(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(out / "vecs.npz", dir=v / np.linalg.norm(v), rand=np.load(HERE / "rand.npz")["r0"])
    T = tasks(a.fams.split(","), a.per_fam, a.offset)
    jobs = [dict(task=t, sample=s) for s in range(a.samples) for t in T]
    conds = a.conds.split(",") + (["rand_plus", "rand_minus"] if a.random else [])
    json.dump(dict(vars(a), sd=sd, alpha=alpha, n_jobs=len(jobs), conds=conds), open(out / "config.json", "w"), indent=1)
    print(f"sd {sd:.3f}, push {alpha:.2f} raw units at layer {a.layer}; {len(jobs)} episodes x {len(conds)} conditions", flush=True)
    model, tok = knob.load_model()
    for c in conds:
        fp = out / f"{c}.jsonl"
        have = {(r["task_id"], r["sample"]) for r in map(json.loads, open(fp))} if fp.exists() else set()
        todo = [j for j in jobs if (j["task"]["id"], j["sample"]) not in have]
        if not todo:
            continue
        spec = {"none": None, "plus": f"{out}/vecs.npz:dir:{a.layer}:{alpha}", "minus": f"{out}/vecs.npz:dir:{a.layer}:{-alpha}",
                "rand_plus": f"{out}/vecs.npz:rand:{a.layer}:{alpha}", "rand_minus": f"{out}/vecs.npz:rand:{a.layer}:{-alpha}"}[c]
        knob.set_steer(model, spec)
        print("condition", c, len(todo), "episodes", flush=True)
        for i in range(0, len(todo), a.batch * 2):
            part, b = todo[i:i + a.batch * 2], a.batch
            while True:
                try:
                    eps = knob.run_episodes(model, tok, part, batch=b, seed=1000 + i, log=lambda s: print(s, flush=True))
                    break
                except RuntimeError as err:
                    if "Memory" not in str(err) or b == 1:
                        raise
                    mx.clear_cache()
                    b = max(1, b // 2)
                    print("out of memory; batch", b, flush=True)
            with open(fp, "a") as fh:
                for e in eps:
                    fh.write(json.dumps(dict(e, cond=c)) + "\n")
    knob.set_steer(model, None)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
