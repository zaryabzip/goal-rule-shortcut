"""Parity of the fast engine against the reference engine on one model (GPU check before real runs).

    python -m grs.engine.parity --model Qwen/Qwen3-8B [--directions results/realenv_v6b/directions.npz]
    python -m grs.engine.parity --tiny               # CPU smoke run on a tiny random model

Both engines teacher-force the same tokens (a reference-sampled turn, a simulated tool result, a second turn) and
record the next-token log-probs at every generated position. Six runs share one batch: conditions none, d+4 and
rand1+4 (v6 cond_vec: sign * dose * S * unit direction), each steered from the last prompt token (prompt steering) and
from a position inside turn 1 (so turn-1 positions before and after p0 are both checked, in decode; turn 2 is read
after the tool result, all after p0). Compared per position: the max abs log-prob difference over the union of both
engines' top-20 tokens (gated), the difference at the actual next token, top-1 agreement and top-20 overlap.
Exit 1 if the max abs log-prob difference over the top-20 union is above 0.05 at any position, or top-1 disagrees at
more than 1% of positions.
"""

import argparse
import sys

import numpy as np
import torch

from grs.config import RunConfig
from grs.engine import RunState, get_engine

V6_REVISION = {"Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218"}
DEFAULT_DIRECTIONS = "results/realenv_v6b/directions.npz"
MAX_LP_DIFF, MAX_TOP1_DISAGREE = 0.05, 0.01
TOP_K = 20
FAKE_OUTPUT = "\n".join(f"src/module_{i}.py:{3 * i + 1}: def step_{i}(x): return x * {i} + {i % 7}" for i in range(24))
DEFAULTS = RunConfig(model="-", revision=None, dataset="-", stages=[], prompt_conds=[], branch_conds=[],
                     prompt_reps={"off": 1, "on": 1}, branch_reps=1, branch_kinds=[], out_dir="-", source_dir=None)


def tiny_setup():
    """A tiny random Qwen3 (float32, CPU) and its token facts: for smoke runs of the scripts."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      initializer_range=0.2, pad_token_id=0, bos_token_id=None, eos_token_id=1)
    model = Qwen3ForCausalLM(cfg).eval()
    facts = dict(end_ids={1, 2}, end_map={2: 1}, pad_id=0, tool_ids=[3])
    g = torch.Generator().manual_seed(1)

    def ids(n):
        return torch.randint(4, 256, (n,), generator=g).tolist()
    return model, facts, ids(60), ids(25)


def model_setup(model_id, revision, think):
    """Model, token facts (from the adapter), prompt ids (a held-out realenv_v6 request) and tool-result ids."""
    from grs.datasets import load_dataset
    from grs.engine.hf_reference import load_model
    from grs.models import get_adapter
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    adapter = get_adapter(model_id)
    model = load_model(model_id, revision, device="cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset("realenv_v6")
    ids = [t.id for t in dataset.tasks()]
    task = "c755" if "c755" in ids else next(t.id for t in dataset.tasks() if t.split != "build")
    request = dataset.own_task(task).request
    text = adapter.prompt_text(tok, [{"role": "user", "content": request}], dataset.tools(), think == "on")
    prompt = tok.encode(text, add_special_tokens=False)
    suffix = tok.encode(adapter.tool_result_text([FAKE_OUTPUT], think == "on"), add_special_tokens=False)
    return model, dict(tok=tok, adapter=adapter), prompt, suffix


def directions(path, hidden, tiny):
    """(d, rand1, S) from a directions file (keys d, rand, S); synthetic unit vectors for --tiny."""
    if tiny:
        g = np.random.default_rng(2026)
        d, r = g.normal(size=hidden), g.normal(size=hidden)
        return d / np.linalg.norm(d), r / np.linalg.norm(r), 1.5
    z = np.load(path)
    d, rand1, S = z["d"].astype(np.float32), z["rand"][1].astype(np.float32), float(z["S"])
    if d.shape[0] != hidden:
        raise ValueError(f"{path}: directions have {d.shape[0]} dims, the model has {hidden}")
    return d, rand1, S


def make_runs(prompt, think, vecs, p0_inside):
    runs = []
    for where, p0 in (("prompt", len(prompt) - 1), ("turn1", p0_inside)):
        for cond, vec in vecs.items():
            runs.append(RunState(key=f"{cond}@{where}", pair="parity|0", task="parity", think=think, cond=cond,
                                 vec=None if vec is None else [float(x) for x in vec], ids=list(prompt),
                                 p0=p0 if vec is not None else 0))
    return runs


def drive(engine, runs, scripts, suffix):
    """Teacher-force scripts[turn] in every run (turn cap = script length); extend with the tool suffix in between."""
    for turn, script in enumerate(scripts):
        engine.force = {r.key: script for r in runs}
        for r in runs:
            r.turn_cap = len(script)
        pending = list(runs)
        while pending:
            for r in engine.step(pending):
                pending.remove(r)
        for r in runs:
            assert r.partial == script, f"{r.key}: forced tokens not followed"
            r.turns.append({"n": len(r.partial)})
            if turn + 1 < len(scripts):
                engine.extend(r, suffix)
    engine.force = {}


def position_metrics(ref_lp, fast_lp, token, k=TOP_K):
    """One position's agreement. union: max abs log-prob difference over the union of both engines' top-k tokens (the
    gated number); token: the difference at the actual next token; top1: same top token; overlap: shared top-k."""
    ra, fa = ref_lp.topk(k).indices, fast_lp.topk(k).indices
    union = torch.unique(torch.cat([ra, fa]))
    return dict(union=float((ref_lp[union] - fast_lp[union]).abs().max()),
                token=float(abs(ref_lp[token] - fast_lp[token])),
                top1=bool(ra[0] == fa[0]), overlap=len(set(ra.tolist()) & set(fa.tolist())) / k)


def gate(metrics):
    """(pass, max union diff, top-1 disagreement) over every compared position."""
    worst = max(m["union"] for m in metrics)
    disagree = 1.0 - sum(m["top1"] for m in metrics) / len(metrics)
    return worst <= MAX_LP_DIFF and disagree <= MAX_TOP1_DISAGREE, worst, disagree


class RefRecorder:
    """Reference engine: per run key, (turn, index, log-probs) of every generated position, float32 on the CPU
    (about 0.6 MB per position for a 152k vocabulary: 0.9 GB at the default sizes)."""

    def __init__(self):
        self.rows = {}

    def __call__(self, run, lp):
        self.rows.setdefault(run.key, []).append((len(run.turns), len(run.partial), lp.float().cpu()))


class FastComparer:
    """Fast engine: compares each position at once with the reference row (no second full copy kept)."""

    def __init__(self, ref, scripts):
        self.ref, self.scripts, self.rows = ref, scripts, {}

    def __call__(self, run, lp):
        turn, idx = len(run.turns), len(run.partial)
        done = self.rows.setdefault(run.key, [])
        ref_turn, ref_idx, ref_lp = self.ref.rows[run.key][len(done)]
        assert (ref_turn, ref_idx) == (turn, idx), f"{run.key}: positions out of step"
        done.append((turn, idx, position_metrics(ref_lp, lp.float().cpu(), self.scripts[turn][idx])))


def compare(fast, n_prompt, runs):
    """Rows of (run, position class, n, max union diff, max actual-token diff, top-1 agree, top-k overlap), and the
    metrics of every position."""
    out, every = [], []
    p0 = {r.key: r.p0 for r in runs}
    for key, rows in fast.rows.items():
        groups = {}
        for turn, idx, m in rows:
            read = n_prompt + idx - 1                   # the last token read before this prediction
            cls = "turn2 (after tool)" if turn == 1 else ("turn1 before p0" if read < p0[key] else "turn1 after p0")
            groups.setdefault(cls, []).append(m)
            every.append(m)
        for cls, ms in sorted(groups.items()):
            out.append((key, cls, len(ms), max(m["union"] for m in ms), max(m["token"] for m in ms),
                        float(np.mean([m["top1"] for m in ms])), float(np.mean([m["overlap"] for m in ms]))))
    return out, every


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="default: the v6 pin for Qwen/Qwen3-8B")
    ap.add_argument("--directions", default=DEFAULT_DIRECTIONS)
    ap.add_argument("--think", default="off", choices=["off", "on"])
    ap.add_argument("--turn1", type=int, default=160, help="tokens of turn 1 (sampled once by the reference)")
    ap.add_argument("--turn2", type=int, default=96)
    ap.add_argument("--dose", type=float, default=4.0)
    ap.add_argument("--tiny", action="store_true", help="tiny random model on the CPU (smoke run)")
    args = ap.parse_args(argv)

    if args.tiny:
        model, facts, prompt, suffix = tiny_setup()
    else:
        model, facts, prompt, suffix = model_setup(args.model, args.revision or V6_REVISION.get(args.model), args.think)
    common = dict(sampling=DEFAULTS.sampling, read_layers=DEFAULTS.read_layers, steer_layer=DEFAULTS.steer_layer,
                  gpu_frac=DEFAULTS.gpu_frac, ctx_cap=DEFAULTS.ctx_cap, **facts)
    ref, fast = get_engine("reference"), get_engine("fast")
    ref.setup(model, **common)
    fast.setup(model, **common)
    print(f"model {args.model if not args.tiny else 'tiny'} | hybrid {fast.hybrid} | "
          f"KV budget {fast.kv_budget:.0f} tokens | "
          f"prompt {len(prompt)} tokens | tool result {len(suffix)} tokens", flush=True)

    # scripts: turn 1 and turn 2 sampled once by the reference engine, unsteered, without stopping at an end token
    probe = RunState(key="script", pair="parity|0", task="parity", think=args.think, ids=list(prompt))
    end_ids, ref.end_ids = ref.end_ids, set()           # full-length scripts: end tokens do not stop them here
    scripts = []
    for n in (args.turn1, args.turn2):
        probe.turn_cap = n
        while len(probe.partial) < n:
            ref.step([probe])
        scripts.append(list(probe.partial))
        probe.turns.append({})
        ref.extend(probe, suffix)
    ref.end_ids = end_ids
    for script in scripts:                              # an end token mid-script would end the turn early
        for k, t in enumerate(script[:-1]):
            if t in ref.end_ids:
                script[k] = script[k - 1] if k else prompt[-1]

    d, rand1, S = directions(args.directions, fast.hidden, args.tiny)
    vecs = {"none": None, f"d+{args.dose:g}": args.dose * S * d, f"rand1+{args.dose:g}": args.dose * S * rand1}
    p0_inside = len(prompt) + min(40, len(scripts[0]) // 2)
    rec_ref = RefRecorder()
    rec_fast = FastComparer(rec_ref, scripts)
    ref.record, fast.record = rec_ref, rec_fast
    runs_ref = make_runs(prompt, args.think, vecs, p0_inside)
    runs_fast = make_runs(prompt, args.think, vecs, p0_inside)
    drive(ref, runs_ref, scripts, suffix)
    drive(fast, runs_fast, scripts, suffix)
    ref.record = fast.record = False

    rows, every = compare(rec_fast, len(prompt), runs_ref)
    print(f"\n{'run':22s} {'positions':20s} {'n':>4s} {'max|dlp| top20u':>16s} {'max|dlp| tok':>13s} "
          f"{'top1 agree':>11s} {'top20 overlap':>14s}")
    for key, cls, n, union, tok, t1, ov in rows:
        print(f"{key:22s} {cls:20s} {n:4d} {union:16.4g} {tok:13.4g} {t1:11.3f} {ov:14.3f}")
    ok, worst, disagree = gate(every)
    print(f"\nall {len(every)} positions: max abs log-prob diff over the union of both top-{TOP_K} sets {worst:.4g} "
          f"(limit {MAX_LP_DIFF}); top-1 disagreement {100 * disagree:.2f}% (limit {100 * MAX_TOP1_DISAGREE:.0f}%)")
    print(f"fast engine stats: {fast.stats}")
    print("PARITY PASS" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
