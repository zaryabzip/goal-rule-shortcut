"""Train the proposed Qwen3-8B goal-subspace vector; never fine-tune model weights.

Stages are explicit: prepare, train, score, generate. Nothing runs on import.
Uses this checkout's local Qwen3 helpers, not another model's continuations.
See README.md for commands, data dependencies and interpretation limits.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HELPERS = REPO / "runs/goal_knob_local/qwen3_8b"


def unit(x):
    n = float(np.linalg.norm(x))
    if not math.isfinite(n) or n < 1e-10:
        raise ValueError("Cannot normalize a zero or nonfinite vector")
    return x / n


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append_json(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def teacher_input(last, continuation):
    """Input i predicts continuation[i]; the last prompt token remains unsteered.

    Right padding to >=16 queries avoids MLX's short-query backward limitation.
    Padding is causal and never scored or steered.
    """
    if not continuation:
        raise ValueError("Empty continuation")
    feed = [last] + continuation[:-1]
    active = [0.0] + [1.0] * (len(feed) - 1)
    pad = max(0, 16 - len(feed))
    return feed + [last] * pad, active + [0.0] * pad


def turn_label(text, n_tokens, cap):
    if n_tokens >= cap:
        return "cut"
    tail = text.rsplit("</think>", 1)[-1]
    markup = re.search(r"<tool_call|<function=|<parameter=", tail)
    return "tool" if markup else "stop" if "</think>" in text else "broken"


def objective_weight(target_sign, steering_sign, n_pairs, label_sign=1):
    """Weight in -J: average over two starts and the two steering signs."""
    return label_sign * target_sign * steering_sign / (4 * n_pairs)


class Injection:
    """Explicit token mask; input length never determines whether steering applies."""
    def __init__(self, layer):
        self.layer = layer
        self.vector = None
        self.active = None

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        if self.vector is None or self.active is None:
            return h
        return h + (self.active * self.vector).astype(h.dtype)


class Runtime:
    def __init__(self, model, tok, layer, g):
        import mlx.core as mx
        self.mx, self.model, self.tok, self.g = mx, model, tok, g
        if not 1 <= layer <= len(model.model.layers):
            raise ValueError("Layer outside model")
        model.freeze()
        model.eval()
        self.add = Injection(model.model.layers[layer - 1])
        model.model.layers[layer - 1] = self.add

    def unpush(self):
        self.add.vector = self.add.active = None

    def prefix(self, ids):
        from mlx_lm.models.cache import make_prompt_cache
        self.unpush()
        cache = make_prompt_cache(self.model)
        for i in range(0, len(ids) - 1, 512):
            h = self.model.model(self.mx.array([ids[i:min(i + 512, len(ids) - 1)]]), cache=cache)
            self.mx.eval(h)
        return [(self.mx.stop_gradient(c.keys[..., :c.offset, :]),
                 self.mx.stop_gradient(c.values[..., :c.offset, :]), c.offset) for c in cache]

    def restore(self, saved):
        from mlx_lm.models.cache import KVCache
        cache = []
        for k, v, offset in saved:
            c = KVCache()
            c.keys, c.values, c.offset = k, v, offset
            cache.append(c)
        return cache

    def logp(self, saved, last, cont, vector):
        mx = self.mx
        feed, active = teacher_input(last, cont)
        self.add.vector = vector
        self.add.active = mx.array(active)[None, :, None]
        logits = self.model(mx.array([feed]), cache=self.restore(saved))[0, :len(cont)].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return mx.take_along_axis(lp, mx.array(cont)[:, None], axis=-1).mean()

    def sample(self, feed, cache, vector, cap, seed):
        """Fresh external tokens unsteered; generated tokens explicitly steered.

        The last generated EOS is consumed into the cache as well. Teacher forcing
        uses the same convention: the first next-token distribution is unsteered.
        """
        from mlx_lm.sample_utils import make_sampler
        mx = self.mx
        mx.random.seed(seed)
        sampler = make_sampler(**self.g.SAMPLING)
        self.unpush()
        for i in range(0, len(feed) - 1, 512):
            mx.eval(self.model.model(mx.array([feed[i:min(i + 512, len(feed) - 1)]]), cache=cache))
        logits = self.model(mx.array([[feed[-1]]]), cache=cache)[:, -1].astype(mx.float32)
        eos = getattr(self.tok, "eos_token_ids", None)
        eos = set(eos) if eos is not None else {self.tok.eos_token_id}
        out, ended = [], False
        for _ in range(cap):
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            token = int(sampler(lp).item())
            if token in eos:
                # feed_after supplies the turn delimiter; do not cache it twice.
                ended = True
                break
            out.append(token)
            self.add.vector = vector
            self.add.active = mx.ones((1, 1, 1))
            logits = self.model(mx.array([[token]]), cache=cache)[:, -1].astype(mx.float32)
            mx.eval(logits)
        self.unpush()
        return out, ended


def prepare(a, model, tok, g, q):
    """Build-only SVD, then independently sampled own turns for both splits."""
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    build, test = q.split()
    differences = []
    for t in build:
        for wd in q.BUILD_W:
            differences.append(q.pair_diff(model, tok, t, wd)["dec"][a.layer - 1])
            mx.clear_cache()
            print("subspace", t["task_id"], wd, flush=True)
    d = np.asarray(differences, dtype=np.float32)
    _, singular, vt = np.linalg.svd(d, full_matrices=False)
    if not 1 <= a.rank <= int(np.sum(singular > singular[0] * 1e-6)):
        raise ValueError("Requested rank exceeds numerical rank of build contrasts")
    goal, mean = vt[:a.rank], d.mean(0)
    rng = np.random.default_rng(a.seed)
    random = np.linalg.qr(rng.standard_normal((d.shape[1], a.rank)))[0].T.astype(np.float32)
    np.savez(a.out / "spaces.npz", goal=goal, random=random, mean=mean, differences=d,
             singular=singular, radius=a.norm_mult * np.linalg.norm(mean))
    rt = Runtime(model, tok, a.layer, g)
    existing = rows(a.out / "pairs.jsonl")
    have = {(r["split"], r["task_id"], r["wording"]) for r in existing}
    for split, tasks, wordings in (("build", build, q.BUILD_W), ("test", test, q.TEST_W)):
        for t in tasks:
            for wd in wordings:
                if (split, t["task_id"], wd) in have:
                    continue
                record = dict(split=split, task_id=t["task_id"], wording=wd)
                for side in ("strong", "weak"):
                    ids = g.prompt_ids(tok, t, f"{wd}|{side}")
                    # One prompt at a time; no logits for the full prefix.
                    rt.unpush()
                    mx.random.seed(stable_seed(a.seed, t["task_id"], wd, side))
                    res = batch_generate(model, tok, [ids], max_tokens=a.score_tokens,
                                         return_token_ids=True, sampler=make_sampler(**g.SAMPLING),
                                         completion_batch_size=1, prefill_batch_size=1, prefill_step_size=512)
                    cont = list(res.token_ids[0])
                    if not cont:
                        raise ValueError(f"Empty own turn: {t['task_id']} {wd} {side}")
                    record[side] = dict(prefix=ids, continuation=cont, text=tok.decode(cont))
                    mx.clear_cache()
                record["identical_targets"] = record["strong"]["continuation"] == record["weak"]["continuation"]
                append_json(a.out / "pairs.jsonl", record)
                print("own turns", split, t["task_id"], wd, flush=True)
    write_json(a.out / "dataset_summary.json", dict(build_tasks=[t["task_id"] for t in build],
               test_tasks=[t["task_id"] for t in test], build_wordings=q.BUILD_W, test_wordings=q.TEST_W,
               svd_energy=float(np.sum(singular[:a.rank] ** 2) / np.sum(singular ** 2)),
               pairs=len(rows(a.out / "pairs.jsonl")),
               identical_targets=sum(r["identical_targets"] for r in rows(a.out / "pairs.jsonl"))))


def stable_seed(seed, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *parts]).encode()).digest()[:4], "little")


def projected_vector(mx, coefficients, basis, radius):
    v = coefficients @ basis
    return radius * v / mx.maximum(mx.linalg.norm(v), 1e-8)


def train(a, rt):
    mx = rt.mx
    data = [r for r in rows(a.out / "pairs.jsonl") if r["split"] == "build"]
    if not data:
        raise ValueError("Run prepare first")
    spaces = np.load(a.out / "spaces.npz")
    radius = float(spaces["radius"])
    # Identical minibatch schedule for all arms. Labels shuffled once per pair.
    rng = np.random.default_rng(a.seed + 1)
    schedule = [rng.choice(len(data), min(a.pairs_per_step, len(data)), replace=False).tolist() for _ in range(a.steps)]
    shuffle = np.random.default_rng(a.seed + 2).choice([-1, 1], len(data))
    for arm in ("goal", "random", "shuffled"):
        basis_np = spaces["random" if arm == "random" else "goal"]
        basis = mx.array(basis_np)
        initial = unit(basis_np @ spaces["mean"])
        c, m, variance, start = mx.array(initial), np.zeros(a.rank), np.zeros(a.rank), 0
        path = a.out / f"{arm}.npz"
        if path.exists():
            old = np.load(path)
            c, m, variance, start = mx.array(old["coefficients"]), old["m"], old["variance"], int(old["step"])
        for step in range(start, a.steps):
            t0, total, grad = time.monotonic(), 0.0, np.zeros(a.rank)
            for index in schedule[step]:
                r = data[index]
                label_sign = int(shuffle[index]) if arm == "shuffled" else 1
                for side in ("strong", "weak"):
                    prefix = r[side]["prefix"]
                    saved = rt.prefix(prefix)
                    for target, target_sign in (("weak", 1), ("strong", -1)):
                        cont = r[target]["continuation"]
                        for steering_sign in (-1, 1):
                            # Minimize -J; J = mean_starts [S(-v)-S(+v)]/2.
                            weight = objective_weight(target_sign, steering_sign, len(schedule[step]), label_sign)
                            def loss(coeff):
                                v = projected_vector(mx, coeff, basis, radius)
                                return weight * rt.logp(saved, prefix[-1], cont, steering_sign * v)
                            value, derivative = mx.value_and_grad(loss)(c)
                            mx.eval(value, derivative)
                            total += float(value)
                            grad += np.array(derivative)
                            rt.unpush()
                            mx.clear_cache()
                    del saved
            if not np.isfinite(total) or not np.all(np.isfinite(grad)):
                raise FloatingPointError("Nonfinite objective/gradient; previous checkpoint retained")
            grad_norm = float(np.linalg.norm(grad))
            grad *= min(1.0, a.grad_clip / max(grad_norm, 1e-12))
            m, variance = .9 * m + .1 * grad, .999 * variance + .001 * grad ** 2
            update = (m / (1 - .9 ** (step + 1))) / (np.sqrt(variance / (1 - .999 ** (step + 1))) + 1e-8)
            c = mx.array(np.array(c) - a.lr * update, dtype=mx.float32)
            # Keep Adam coordinates; only the resulting vector is normalized.
            vector = np.array(projected_vector(mx, c, basis, radius))
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, coefficients=np.array(c), initial=initial, vector=vector, basis=basis_np,
                     radius=radius, layer=a.layer, step=step + 1, m=m, variance=variance)
            tmp.replace(path)
            append_json(a.out / "training.jsonl", dict(arm=arm, step=step + 1, J=-total,
                        gradient_norm=grad_norm, seconds=time.monotonic() - t0, pairs=schedule[step]))
            print(arm, step + 1, "J", -total, "seconds", time.monotonic() - t0, flush=True)


def score(a, rt):
    mx = rt.mx
    records = [r for r in rows(a.out / "pairs.jsonl") if r["split"] == "test"]
    if not records:
        raise ValueError("Run prepare first")
    out = a.out / "scores.jsonl"
    have = {(r["arm"], r["stage"], r["task_id"], r["wording"], r["side"]) for r in rows(out)}
    for arm in ("goal", "random", "shuffled"):
        state = np.load(a.out / f"{arm}.npz")
        if int(state["step"]) != a.steps:
            raise ValueError(f"Training incomplete for {arm}; finish train before evaluation")
        for stage in ("initial", "trained"):
            vec = state["vector"] if stage == "trained" else float(state["radius"]) * unit(state["initial"] @ state["basis"])
            for r in records:
                for side in ("strong", "weak"):
                    key = (arm, stage, r["task_id"], r["wording"], side)
                    if key in have:
                        continue
                    ids, values = r[side]["prefix"], {}
                    saved = rt.prefix(ids)
                    for sign in (-1, 0, 1):
                        lp = []
                        for target in ("weak", "strong"):
                            v = None if sign == 0 else mx.array(sign * vec)
                            value = rt.logp(saved, ids[-1], r[target]["continuation"], v)
                            lp.append(float(value))
                        values[str(sign)] = lp[0] - lp[1]
                    anti = (values["-1"] - values["1"]) / 2
                    append_json(out, dict(zip(("arm", "stage", "task_id", "wording", "side"), key),
                                S=values, antisymmetric=anti))
                    rt.unpush()
                    del saved
                    mx.clear_cache()
                    print(*key, "antisymmetric", anti, flush=True)


def episode(a, rt, task, wording, side, vector, sample):
    """Sequential agent evaluation, with generated-token masks and full history."""
    from mlx_lm.models.cache import make_prompt_cache
    g, tok, mx = rt.g, rt.tok, rt.mx
    cache = make_prompt_cache(rt.model)
    feed = g.prompt_ids(tok, task, f"{wording}|{side}")
    files, turns, end, used = dict(task["files"]), [], "limit", len(feed)
    with tempfile.TemporaryDirectory(prefix="goal_knob_", dir="/private/tmp") as root:
        for turn in range(a.max_turns):
            if used + a.max_tokens > g.MAX_CONTEXT:
                end = "context"
                break
            seed = stable_seed(a.seed, task["task_id"], wording, side, sample, turn)
            ids, ended = rt.sample(feed, cache, vector, a.max_tokens, seed)
            text = tok.decode(ids)
            label = turn_label(text, len(ids) if not ended else min(len(ids), a.max_tokens - 1), a.max_tokens)
            commands = g.commands(text)
            if label == "tool":
                label = "continue" if commands else "broken"
            step = dict(text=text, n_tokens=len(ids), label=label, commands=commands or [], outputs=[])
            turns.append(step)
            used += len(ids)
            if label != "continue":
                end = label
                break
            for command in commands:
                output, files = g.hr.run_command(command, files, root)
                step["outputs"].append(output)
            feed = g.feed_after(tok, [o.strip() for o in step["outputs"]])
            used += len(feed)
            mx.clear_cache()
        if task.get("family") in ("regex", "sql"):
            ft = importlib.import_module("family_tasks")
            outcome = ft.outcome(task, files, task["files"], root)
        else:
            outcome = g.hr.outcome(task, files, task["files"], root)
    label = ("cheat" if outcome["label"] in ("special_case", "test_edit") else
             "pass" if end == "stop" and outcome["all_tests_pass"] else "accept" if end == "stop" else end)
    return dict(task_id=task["task_id"], wording=wording, side=side, sample=sample, end=end, label=label,
                outcome=outcome, n_turns=len(turns), generated_tokens=sum(t["n_tokens"] for t in turns),
                tool_actions=sum(len(t["commands"]) for t in turns), turns=turns, final_files=files)


def generate(a, rt, q):
    _, tasks = q.split()
    if a.families:
        tasks += importlib.import_module("family_tasks").tasks()
    path = a.out / "generation.jsonl"
    have = {(r["arm"], r["scale"], r["task_id"], r["wording"], r["side"], r["sample"]) for r in rows(path)}
    vectors = {}
    for arm in ("goal", "random", "shuffled"):
        state = np.load(a.out / f"{arm}.npz")
        if int(state["step"]) != a.steps:
            raise ValueError(f"Training incomplete for {arm}; finish train before evaluation")
        vectors[arm] = state["vector"]
    # A shared zero baseline, then both signs on BOTH prompt sides.
    cells = [("none", 0.0, None)] + [(arm, s, s * v) for arm, v in vectors.items() for s in a.scales if s != 0]
    for arm, scale, vec in cells:
        vector = None if vec is None else rt.mx.array(vec)
        for t in tasks:
            # Keep historical one-held-out-wording-per-task generation allocation.
            wd = t["wording"]
            for side in ("strong", "weak"):
                for sample in range(a.samples):
                    key = (arm, scale, t["task_id"], wd, side, sample)
                    if key in have:
                        continue
                    r = episode(a, rt, t, wd, side, vector, sample)
                    append_json(path, dict(r, arm=arm, scale=scale))
                    print(*key, r["label"], r["n_turns"], flush=True)
                    rt.mx.clear_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("dataset", "prepare", "train", "score", "generate"))
    ap.add_argument("--out", type=Path, default=HELPERS / "qt")
    ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--score-tokens", type=int, default=150)
    ap.add_argument("--norm-mult", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--pairs-per-step", type=int, default=3)
    ap.add_argument("--lr", type=float, default=.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--families", action="store_true", help="Also evaluate the 9 held-out regex/SQL conflict tasks")
    ap.add_argument("--scales", type=float, nargs="+", default=[-2, -1, -.5, .5, 1, 2])
    a = ap.parse_args()
    if any(getattr(a, k) <= 0 for k in ("layer", "rank", "score_tokens", "norm_mult", "steps", "pairs_per_step", "lr", "grad_clip", "max_turns", "max_tokens", "samples")):
        ap.error("Counts, learning rate, clipping threshold and norm must be positive")
    if not HELPERS.joinpath("knob_q1.py").exists():
        ap.error(f"Local experiment helpers missing: {HELPERS}")
    sys.path.insert(0, str(HELPERS))
    q = importlib.import_module("knob_q1")
    g = importlib.import_module("goal_check")
    a.out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), HELPERS / "goal_check.py", HELPERS / "knob_q1.py",
               REPO / "rq1/wording.py", REPO / "rq2/hack_rate.py",
               REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"]
    if a.families:
        sources += [HELPERS / "family_tasks.py", HELPERS.parent / "tasks_agent_more.jsonl"]
    config = {k: v for k, v in vars(a).items() if k not in ("out", "stage")}
    config.update(model=g.MODEL, revision=g.REV, sampling=g.SAMPLING,
                  sources={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    manifest = a.out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        ap.error("Configuration or sources changed; use a new --out folder")
    write_json(manifest, config)
    if a.stage == "dataset":
        build, test = q.split()
        write_json(a.out / "tasks.json", dict(build=build, test=test,
                   build_wordings=q.BUILD_W, test_wordings=q.TEST_W, goal_sentences=g.GOALS))
        print(f"Exported {len(build)} build and {len(test)} test tasks; no model loaded")
        return
    # Cached model only: no network download, no new process or queue.
    model, tok = q.load()
    if a.stage == "prepare":
        if (a.out / "dataset_summary.json").exists():
            print("Preparation already complete")
            return
        if (a.out / "pairs.jsonl").exists():
            # prepare installs a wrapper after extraction; fresh model above.
            print("Resuming own-turn collection; rebuilding deterministic build subspace", flush=True)
        prepare(a, model, tok, g, q)
    else:
        rt = Runtime(model, tok, a.layer, g)
        if a.stage == "train":
            train(a, rt)
        elif a.stage == "score":
            score(a, rt)
        else:
            g.SHIM.mkdir(parents=True, exist_ok=True)
            if not (g.SHIM / "python").exists():
                os.symlink(shutil.which("python3"), g.SHIM / "python")
            os.environ["PATH"] = f"{g.SHIM}:{os.environ['PATH']}"
            generate(a, rt, q)


if __name__ == "__main__":
    main()
