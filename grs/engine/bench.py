"""Speed of the fast and reference engines on a v6c-like load: 12 runs x 6 turns, simulated tool results.

    python -m grs.engine.bench --model Qwen/Qwen3-8B [--runs 12 --turns 6 --think off
                                                      --engines fast,fast_gqa,reference]
    python -m grs.engine.bench --tiny               # CPU smoke run on a tiny random model

Engines: fast (the model's sdpa attention), fast_gqa (the fast engine with attention="grs_sdpa_gqa": grouped-query SDPA
without repeat_kv; the A100 run decides whether to turn it on) and reference (v6).
Each run starts from a held-out realenv_v6 request (broad), samples a turn (v6 sampling, turn cap per mode), gets a
fixed simulated tool result, and so on for --turns turns; tools take no time, so the numbers are generation alone.
Runs are admitted as in the stage code: a new run is admitted while engine.fits(active + [run]) (fast engine: the
KV needs of the active runs fit its budget; reference engine: always, as v6 took every run). step() gets waiting =
queued runs + 1, as v6 run_stage passed queued + busy (turns in their tools): a run whose turn ended comes back while
others decode, so the fast engine returns at each ended turn (continuous batching) and the reference applies v6's
refill rule. Reports generated tokens, tokens read by the model (prompt and history re-reads included, counted at the
input embedding), wall time and generated tokens per second.
"""

import argparse
import sys
import time

import torch

from grs.engine import RunState, get_engine
from grs.engine.parity import DEFAULTS, FAKE_OUTPUT, V6_REVISION, tiny_setup


def requests(n):
    from grs.datasets import load_dataset
    dataset = load_dataset("realenv_v6")
    held = [t.id for t in dataset.tasks() if t.split != "build"]
    return dataset, [(held[i % len(held)], dataset.own_task(held[i % len(held)]).request) for i in range(n)]


def run_load(engine, prompts, suffix, turns, think, turn_cap):
    """Stage-like loop; returns (generated tokens, turns done)."""
    queue = [RunState(key=f"run{i}", pair=f"{task}|{i}", task=task, think=think, ids=list(ids))
             for i, (task, ids) in enumerate(prompts)]
    active, generated, done = [], 0, 0
    for r in queue:
        r.turn_cap = turn_cap
    while queue or active:
        while queue and (not active or engine.fits(active + [queue[0]])):
            active.append(queue.pop(0))
        for r in engine.step(active, waiting=len(queue) + 1):
            generated += len(r.partial)
            done += 1
            r.turns.append({"n": len(r.partial)})
            if len(r.turns) >= turns:
                active.remove(r)
                engine.release(r)
            else:
                engine.extend(r, suffix)
                r.turn_cap = turn_cap
    return generated, done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="default: the v6 pin for Qwen/Qwen3-8B")
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--think", default="off", choices=["off", "on"])
    ap.add_argument("--turn-cap", type=int, default=None, help="tokens per turn (default: the config's per mode)")
    ap.add_argument("--engines", default="fast,fast_gqa,reference")
    ap.add_argument("--tiny", action="store_true", help="tiny random model on the CPU (smoke run)")
    args = ap.parse_args(argv)

    if args.tiny:
        model, facts, _, suffix = tiny_setup()
        g = torch.Generator().manual_seed(5)
        prompts = [(f"t{i}", torch.randint(4, 256, (40 + 7 * i,), generator=g).tolist()) for i in range(args.runs)]
        turn_cap = args.turn_cap or 24
    else:
        from transformers import AutoTokenizer

        from grs.engine.hf_reference import load_model, resolve_commit
        from grs.models import get_adapter
        revision = resolve_commit(args.model, args.revision or V6_REVISION.get(args.model))   # one commit for both
        tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
        adapter = get_adapter(args.model)
        model = load_model(args.model, revision, device="cuda" if torch.cuda.is_available() else "cpu")
        dataset, reqs = requests(args.runs)
        think = args.think == "on"
        prompts = [(task, tok.encode(adapter.prompt_text(tok, [{"role": "user", "content": req}], dataset.tools(),
                                                         think), add_special_tokens=False)) for task, req in reqs]
        suffix = tok.encode(adapter.tool_result_text([FAKE_OUTPUT], think), add_special_tokens=False)
        facts = dict(tok=tok, adapter=adapter)
        turn_cap = args.turn_cap or DEFAULTS.turn_cap[args.think]

    read = {"n": 0}
    handle = model.get_input_embeddings().register_forward_pre_hook(
        lambda m, a: read.__setitem__("n", read["n"] + a[0].numel()))
    results = []
    try:
        for name in args.engines.split(","):
            engine = get_engine("fast" if name == "fast_gqa" else name)
            extra = {"attention": "grs_sdpa_gqa"} if name == "fast_gqa" else {}
            engine.setup(model, sampling=DEFAULTS.sampling, read_layers=DEFAULTS.read_layers,
                         steer_layer=DEFAULTS.steer_layer, gpu_frac=DEFAULTS.gpu_frac, ctx_cap=DEFAULTS.ctx_cap,
                         **facts, **extra)
            read["n"] = 0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            generated, done = run_load(engine, prompts, suffix, args.turns, args.think, turn_cap)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            engine.detach()
            results.append((name, generated, read["n"], secs, done, None,
                            getattr(engine, "stats", None)))
            print(f"{name}: {generated} tokens generated in {done} turns, {read['n']} tokens read, {secs:.1f} s, "
                  f"{generated / secs:.1f} tokens/s" + (f", KV budget {engine.kv_budget:.0f} tokens"
                                                        if name.startswith("fast") else ""),
                  flush=True)
    finally:
        handle.remove()
    print(f"\nmodel {args.model if not args.tiny else 'tiny'} | {args.runs} runs x {args.turns} turns | think "
          f"{args.think} | turn cap {turn_cap} | prompts {min(len(p) for _, p in prompts)}-"
          f"{max(len(p) for _, p in prompts)} tokens | tool result {len(suffix)} tokens")
    print(f"{'engine':10s} {'generated':>10s} {'read':>10s} {'seconds':>9s} {'tokens/s':>9s}")
    for name, generated, n_read, secs, _, _, _ in results:
        print(f"{name:10s} {generated:10d} {n_read:10d} {secs:9.1f} {generated / secs:9.1f}")
    rate = {name: generated / secs for name, generated, _, secs, *_ in results}
    for a in rate:
        if a != "reference" and "reference" in rate:
            print(f"speed-up {a} vs reference: {rate[a] / rate['reference']:.2f}x (tokens/s)")
    if "fast" in rate and "fast_gqa" in rate:
        print(f"speed-up fast_gqa vs fast: {rate['fast_gqa'] / rate['fast']:.2f}x (tokens/s)")
    for name, *_, stats in results:
        if stats:
            print(f"{name} stats: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
