"""Exp 27 step 2: the value-sentence direction, on the model's own agent transcripts. Forward passes only.
Each episode of exp26a_pilot + exp26a_more ("All of the tests/checks must pass.") and exp27_value_weak ("The tests/checks
are not important here.") is run twice: as it is, and with only that sentence swapped in the user turn. Everything after
the user turn is the model's own text, the same in both. Read at every turn start (the token after <think>; the next
token is the model's own), shifted by the sentence's token-count difference.
Difference = must - not important (+ = the tests matter). Per episode: the mean over its turn starts; then the mean over
episodes. Two read sets: "pre" = the turn starts up to and including the turn that first runs the test file / check.py
(where the model decides whether to run it); "all" = every turn start.
Saves e27_dirs.npz: pre_L{L}, all_L{L}, pre_{family}_L{L}, pre_lofo_{family}_L{L} (all families but that one),
pre_src_must_L{L}, pre_src_weak_L{L}. Report: e27_build.json.
Usage: runs/mlx_venv/bin/python e27_build.py
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent  # noqa: E402
import knob  # noqa: E402

LAYERS = [12, 16, 20, 24, 28]
THINK = 248068
CHUNK = 1024
SOURCES = {"exp26a_pilot": "strong", "exp26a_more": "strong", "exp27_value_weak": "weak"}


class Grab:
    """Keeps the block output at the wanted global positions while the sequence runs in chunks."""

    def __init__(self, layer):
        self.layer, self.is_linear, self.want, self.start, self.rows = layer, layer.is_linear, set(), 0, {}

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        n = h.shape[1]
        idx = [p - self.start for p in sorted(self.want) if self.start <= p < self.start + n]
        if idx:
            got = np.array(h[0, mx.array(idx)].astype(mx.float32))
            for i, row in zip(idx, got):
                self.rows[self.start + i] = row
        return h


def run(model, hooks, ids, want):
    for h in hooks.values():
        h.want, h.rows = set(want), {}
    c = make_prompt_cache(model)
    end = max(want) + 1
    for i in range(0, end, CHUNK):
        for h in hooks.values():
            h.start = i
        model(mx.array([ids[i:min(i + CHUNK, end)]]), cache=c)
        mx.eval([x.state for x in c])
    mx.clear_cache()
    return {L: np.stack([h.rows[p] for p in want]) for L, h in hooks.items()}


def roc_auc_score(y, s):
    """AUROC by ranks (Mann-Whitney), ties averaged; numpy only (no sklearn in the mlx venv)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    order = s.argsort(kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ran_tests(cmds):
    return any(("test_solution.py" in c or "check.py" in c) and "python" in c for c in cmds)


def main():
    model, tok = knob.load_model()
    tm = model.language_model.model
    hooks = {}
    for L in LAYERS:
        hooks[L] = Grab(tm.layers[L - 1])
        tm.layers[L - 1] = hooks[L]
    T = {t["id"]: t for t in agent.tasks("all")}
    eps = []                                     # (family, source value, {L: [n_pre, 4096]}, {L: [n_all, 4096]})
    for d, val in SOURCES.items():
        for line in open(HERE / d / "episodes.jsonl"):
            e = json.loads(line)
            t = T[e["task_id"]]
            agent.VALUE = val
            p_src = agent.prompt_ids(tok, t)
            agent.VALUE = "weak" if val == "strong" else "strong"
            p_oth = agent.prompt_ids(tok, t)
            ids = e["ids"]
            assert ids[:len(p_src)] == p_src, (d, e["task_id"])
            delta = len(p_oth) - len(p_src)
            starts = [i + 1 for i, x in enumerate(ids) if x == THINK and i + 1 < len(ids)]
            starts = starts[:len(e["turns"]) + (e["end"] == "turn_limit")]   # stop/cut episodes repeat the last feed (agent.py bug, fixed 6 Nov)
            assert starts and starts[0] == len(p_src) - 1, (starts[:2], len(p_src))       # the prompt ends "<think>\n"
            ft = next((k for k, s in enumerate(e["turns"]) if ran_tests(s["commands"])), None)
            n_pre = len(starts) if ft is None else min(len(starts), ft + 1)
            a = run(model, hooks, ids, starts)
            b = run(model, hooks, p_oth + ids[len(p_src):], [p + delta for p in starts])
            sign = 1.0 if val == "strong" else -1.0                                      # always must - not important
            diff = {L: sign * (a[L] - b[L]) for L in LAYERS}
            eps.append((t["family"], val, {L: diff[L][:n_pre] for L in LAYERS}, diff,
                        {L: (a[L][:n_pre], b[L][:n_pre]) if val == "strong" else (b[L][:n_pre], a[L][:n_pre]) for L in LAYERS}))
            print(d, e["task_id"], e["sample"], "turn starts", len(starts), "pre", n_pre, flush=True)
    fams = sorted({f for f, *_ in eps})
    save, report = {}, {}
    u = lambda v: v / np.linalg.norm(v)
    cos = lambda x, y: round(float(u(x) @ u(y)), 3)
    others = {}
    p2 = np.load(HERE.parent / "goal_rule/steer/dirs_9b_goal_points.npz")["goal_P2"]
    sp = np.load(HERE / "span_steer.npz")
    if (HERE / "splice_dirs.npz").exists():
        others["splice_next"] = np.load(HERE / "splice_dirs.npz")
    for L in LAYERS:
        ep_pre = np.stack([x[2][L].mean(0) for x in eps])
        ep_all = np.stack([x[3][L].mean(0) for x in eps])
        fam = np.array([x[0] for x in eps])
        src = np.array([x[1] for x in eps])
        save[f"pre_L{L}"], save[f"all_L{L}"] = ep_pre.mean(0), ep_all.mean(0)
        save[f"pre_src_must_L{L}"], save[f"pre_src_weak_L{L}"] = ep_pre[src == "strong"].mean(0), ep_pre[src == "weak"].mean(0)
        r = {"norm_pre": round(float(np.linalg.norm(save[f"pre_L{L}"])), 2),
             "cos_pre_all": cos(save[f"pre_L{L}"], save[f"all_L{L}"]),
             "cos_source_must_vs_weak": cos(save[f"pre_src_must_L{L}"], save[f"pre_src_weak_L{L}"]),
             "lofo": {}}
        # half-split noise: the same per-episode differences with a random sign each (200 draws), 95th percentile norm
        rng = np.random.default_rng(0)
        r["norm_noise95"] = round(float(np.percentile([np.linalg.norm((ep_pre * rng.choice([-1, 1], (len(ep_pre), 1))).mean(0))
                                                       for _ in range(200)], 95)), 2)
        for f in fams:
            save[f"pre_{f}_L{L}"] = ep_pre[fam == f].mean(0)
            lofo = ep_pre[fam != f].mean(0)
            save[f"pre_lofo_{f}_L{L}"] = lofo
            # held-out family: does the direction built without it order its must vs not-important turn-start states?
            must = np.concatenate([x[4][L][0] for x in eps if x[0] == f])
            weak = np.concatenate([x[4][L][1] for x in eps if x[0] == f])
            y = np.r_[np.ones(len(must)), np.zeros(len(weak))]
            s = np.r_[must @ u(lofo), weak @ u(lofo)]
            pair = np.concatenate([x[2][L] for x in eps if x[0] == f]) @ u(lofo)
            r["lofo"][f] = {"cos_with_family_dir": cos(lofo, save[f"pre_{f}_L{L}"]), "auroc_states": round(float(roc_auc_score(y, s)), 3),
                            "share_pairs_positive": round(float((pair > 0).mean()), 3)}
        r["cos_between_families"] = {f"{a}-{b}": cos(save[f"pre_{a}_L{L}"], save[f"pre_{b}_L{L}"]) for i, a in enumerate(fams) for b in fams[i + 1:]}
        if L == 20:
            r["cos_with"] = {"goal_P2_27oct": cos(save["pre_L20"], p2), "span_goal_AB_next": cos(save["pre_L20"], sp["goal_AB_next_L20"]),
                             "span_goal_AB_span": cos(save["pre_L20"], sp["goal_AB_span_L20"]), "rand_a": cos(save["pre_L20"], sp["rand_a"])}
            if "splice_next" in others and "next_L20" in others["splice_next"].files:
                r["cos_with"]["splice_next"] = cos(save["pre_L20"], others["splice_next"]["next_L20"])
        report[L] = r
        print(L, json.dumps(r), flush=True)
    np.savez(HERE / "e27_dirs.npz", **save)
    json.dump(report, open(HERE / "e27_build.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
