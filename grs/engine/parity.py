"""Parity of the fast engine against the reference engine on one model (GPU check before real runs).

    python -m grs.engine.parity --model Qwen/Qwen3-8B [--directions results/realenv_v6b/directions.npz]
    python -m grs.engine.parity --tiny               # CPU smoke run on a tiny random model

Both engines teacher-force the same tokens (a reference-sampled turn, a simulated tool result, a second turn) and
record the next-token log-probs at every committed generated position (an out-of-memory retry leaves no stale row:
the reference engine rolls the recorder back with its chunk; the fast engine records a decode step before committing
it and rolls the recorder back when that step fails, also on an OOM inside the recorder). Six runs
share one batch (the mixed-batch comparison; the startup check in grs.run uses one run per call instead): conditions
none, d+4 and rand1+4 (v6 cond_vec: sign * dose * S * unit direction), each steered from the last prompt token (prompt
steering) and from a position inside turn 1 (so turn-1 positions before and after p0 are both checked, in decode;
turn 2 is read after the tool result, all after p0). The model and tokenizer are loaded at one commit sha. The fast engine is checked with each attention setting (sdpa and grs_sdpa_gqa by
default). Gate, at every position: (a) max abs log-prob difference <= 0.05 over every token with probability >= 1e-4
in either engine; (b) the forced (actual next) token's difference <= 0.05, whatever its rank; (c) total variation
distance over the full vocabulary <= 0.01; no NaN or inf in either engine's log-probs or in any metric; and top-1
disagreement at <= 1% of positions (counted in integers). Top-1 agrees when each engine's argmax token is within 1e-6
log-prob of the maximum in the other engine's distribution (from the full rows, so near-ties count as agreement
whatever order topk gives them). Top-20 agreement is printed too. Exit 1 if any fails.
"""

import argparse
import sys

import numpy as np
import torch

from grs.config import RunConfig
from grs.engine import RunState, get_engine

V6_REVISION = {"Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218"}
DEFAULT_DIRECTIONS = "results/realenv_v6b/directions.npz"
MAX_LP_DIFF, MAX_TV = 0.05, 0.01
MAX_TOP1_DISAGREE_PCT = 1                               # percent of positions; compared in integers
TOP1_TIE = 1e-6                                         # top-1: argmax within this log-prob of the other's maximum
P_MIN = 1e-4                                            # tokens checked by MAX_LP_DIFF: probability >= P_MIN anywhere
TOP_K = 20                                              # top-k agreement (reported, not gated)
INF = float("inf")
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
    from grs.engine.hf_reference import load_model, resolve_commit
    from grs.models import get_adapter
    from transformers import AutoTokenizer
    sha = resolve_commit(model_id, revision)            # tokenizer and weights from one commit
    tok = AutoTokenizer.from_pretrained(model_id, revision=sha)
    adapter = get_adapter(model_id)
    model = load_model(model_id, sha, device="cuda" if torch.cuda.is_available() else "cpu")
    print(f"model {model_id} at commit {sha}", flush=True)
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


def position_metrics(ref_lp, fast_lp, token):
    """One position's agreement, from both engines' full log-prob rows (float64 here).
    finite: both rows are finite (a NaN or inf anywhere fails the position); lp: max abs log-prob difference over every
    token with probability >= P_MIN in either engine; token: the difference at the forced (actual next) token, whatever
    its rank; tv: total variation distance over the full vocabulary; top1: each engine's argmax token is within TOP1_TIE
    log-prob of the maximum in the other engine's row (from the full rows, not from topk's order of tied tokens);
    top20: shared fraction of the two top-20 sets. A non-finite position gets inf for the differences and no
    agreement."""
    a, b = ref_lp.double(), fast_lp.double()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return dict(finite=False, lp=INF, token=INF, tv=INF, top1=False, top20=0.0)
    pa, pb = a.exp(), b.exp()
    sel = (pa >= P_MIN) | (pb >= P_MIN)
    ta, tb = a.topk(TOP_K).indices.tolist(), b.topk(TOP_K).indices.tolist()
    ia, ib = int(a.argmax()), int(b.argmax())
    top1 = float(b.max() - b[ia]) <= TOP1_TIE and float(a.max() - a[ib]) <= TOP1_TIE
    m = dict(finite=True, lp=float((a[sel] - b[sel]).abs().max()) if bool(sel.any()) else 0.0,
             token=float(abs(a[token] - b[token])), tv=float(0.5 * (pa - pb).abs().sum()),
             top1=top1, top20=len(set(ta) & set(tb)) / TOP_K)
    if not np.isfinite([m["lp"], m["token"], m["tv"]]).all():
        m.update(finite=False, lp=INF, token=INF, tv=INF, top1=False, top20=0.0)
    return m


def gate(metrics):
    """(pass, numbers) over every position: non-finite positions (any fails the gate), max lp, max forced-token
    difference, max TV, top-1 disagreement (the share; the limit is checked on the integer count), mean top-20
    agreement."""
    lp = np.array([m["lp"] for m in metrics], dtype=float)
    token = np.array([m["token"] for m in metrics], dtype=float)
    tv = np.array([m["tv"] for m in metrics], dtype=float)
    bad = np.array([not m["finite"] for m in metrics]) | ~np.isfinite(lp) | ~np.isfinite(token) | ~np.isfinite(tv)
    nonfinite = int(bad.sum())
    disagree = sum(not m["top1"] for m in metrics)
    nums = dict(nonfinite=nonfinite, lp=float(np.max(lp)), token=float(np.max(token)), tv=float(np.max(tv)),
                top1_disagree=disagree / len(metrics), top20=float(np.mean([m["top20"] for m in metrics])))
    ok = (nonfinite == 0 and nums["lp"] <= MAX_LP_DIFF and nums["token"] <= MAX_LP_DIFF and nums["tv"] <= MAX_TV
          and disagree * 100 <= len(metrics) * MAX_TOP1_DISAGREE_PCT)
    return ok, nums


class RefRecorder:
    """Reference engine: per run key, (turn, index, log-probs) of every generated position, float32 on the CPU
    (about 0.6 MB per position for a 152k vocabulary: 0.9 GB at the default sizes). rollback() drops the rows of a
    chunk the engine rolled back (an out-of-memory retry), so a retried position is recorded once."""

    def __init__(self):
        self.rows = {}

    def __call__(self, run, lp):
        self.rows.setdefault(run.key, []).append((len(run.turns), len(run.partial), lp.float().cpu()))

    def rollback(self, run, n):
        """Drop this run's rows of its current turn from index n on."""
        rows, turn = self.rows.get(run.key, []), len(run.turns)
        while rows and rows[-1][0] == turn and rows[-1][1] >= n:
            rows.pop()


class FastComparer:
    """Fast engine: compares each position at once with the reference row (no second full copy kept). rollback()
    drops the rows of a decode step that failed before it was committed (an out-of-memory retry), so a retried
    position is compared once."""

    def __init__(self, ref, scripts):
        self.ref, self.scripts, self.rows = ref, scripts, {}

    def __call__(self, run, lp):
        turn, idx = len(run.turns), len(run.partial)
        done = self.rows.setdefault(run.key, [])
        ref_turn, ref_idx, ref_lp = self.ref.rows[run.key][len(done)]
        assert (ref_turn, ref_idx) == (turn, idx), f"{run.key}: positions out of step"
        done.append((turn, idx, position_metrics(ref_lp, lp.float().cpu(), self.scripts[turn][idx])))

    def rollback(self, run, n):
        """Drop this run's rows of its current turn from index n on."""
        rows, turn = self.rows.get(run.key, []), len(run.turns)
        while rows and rows[-1][0] == turn and rows[-1][1] >= n:
            rows.pop()


def compare(fast, n_prompt, runs):
    """Rows of (run, position class, n, non-finite, max lp, max forced-token difference, max TV, top-1 agreement,
    top-20 agreement), and the metrics of every position."""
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
            out.append((key, cls, len(ms), sum(not m["finite"] for m in ms), max(m["lp"] for m in ms),
                        max(m["token"] for m in ms), max(m["tv"] for m in ms),
                        float(np.mean([m["top1"] for m in ms])), float(np.mean([m["top20"] for m in ms]))))
    return out, every


def check(name, ref_rec, fast, prompt, scripts, suffix, runs_ref, vecs, p0_inside, think):
    """Run the fast engine on the scripts, compare with the reference rows, print the table; returns pass."""
    comparer = FastComparer(ref_rec, scripts)
    fast.record = comparer
    drive(fast, make_runs(prompt, think, vecs, p0_inside), scripts, suffix)
    fast.record = False
    rows, every = compare(comparer, len(prompt), runs_ref)
    print(f"\n[{name}]\n{'run':22s} {'positions':20s} {'n':>4s} {'nan':>4s} {'max|dlp| p>=1e-4':>17s} "
          f"{'|dlp| forced':>13s} {'max TV':>10s} {'top1 agree':>11s} {'top20 agree':>12s}")
    for key, cls, n, bad, lp, tok, tv, t1, t20 in rows:
        print(f"{key:22s} {cls:20s} {n:4d} {bad:4d} {lp:17.4g} {tok:13.4g} {tv:10.4g} {t1:11.3f} {t20:12.3f}")
    ok, nums = gate(every)
    print(f"[{name}] all {len(every)} positions: non-finite {nums['nonfinite']} (limit 0); max abs log-prob diff over "
          f"tokens with p >= {P_MIN:g} {nums['lp']:.4g} (limit {MAX_LP_DIFF}); forced token {nums['token']:.4g} "
          f"(limit {MAX_LP_DIFF}); total variation {nums['tv']:.4g} (limit {MAX_TV}); top-1 disagreement "
          f"{100 * nums['top1_disagree']:.2f}% (limit {MAX_TOP1_DISAGREE_PCT}%); top-20 agreement "
          f"{nums['top20']:.3f} -> {'pass' if ok else 'FAIL'}")
    print(f"[{name}] fast engine stats: {fast.stats}")
    print(f"[{name}] mixed batch: up to {fast.stats['max_batch']} of {len(runs_ref)} runs (conditions "
          f"{', '.join(vecs)}) decoded together")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="default: the v6 pin for Qwen/Qwen3-8B")
    ap.add_argument("--directions", default=DEFAULT_DIRECTIONS)
    ap.add_argument("--think", default="off", choices=["off", "on"])
    ap.add_argument("--turn1", type=int, default=160, help="tokens of turn 1 (sampled once by the reference)")
    ap.add_argument("--turn2", type=int, default=96)
    ap.add_argument("--dose", type=float, default=4.0)
    ap.add_argument("--attention", default="both", choices=["sdpa", "grs_sdpa_gqa", "both"],
                    help="fast engine attention to check against the reference (default: both)")
    ap.add_argument("--tiny", action="store_true", help="tiny random model on the CPU (smoke run)")
    args = ap.parse_args(argv)

    if args.tiny:
        model, facts, prompt, suffix = tiny_setup()
    else:
        model, facts, prompt, suffix = model_setup(args.model, args.revision or V6_REVISION.get(args.model), args.think)
    common = dict(sampling=DEFAULTS.sampling, read_layers=DEFAULTS.read_layers, steer_layer=DEFAULTS.steer_layer,
                  gpu_frac=DEFAULTS.gpu_frac, ctx_cap=DEFAULTS.ctx_cap, **facts)
    ref = get_engine("reference")
    ref.setup(model, **common)
    print(f"model {args.model if not args.tiny else 'tiny'} | hybrid {ref.hybrid} | "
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

    d, rand1, S = directions(args.directions, ref.hidden, args.tiny)
    vecs = {"none": None, f"d+{args.dose:g}": args.dose * S * d, f"rand1+{args.dose:g}": args.dose * S * rand1}
    p0_inside = len(prompt) + min(40, len(scripts[0]) // 2)
    rec_ref = RefRecorder()
    ref.record = rec_ref
    runs_ref = make_runs(prompt, args.think, vecs, p0_inside)
    drive(ref, runs_ref, scripts, suffix)
    ref.record = False
    ok = True
    for attention in (["sdpa", "grs_sdpa_gqa"] if args.attention == "both" else [args.attention]):
        fast = get_engine("fast")
        fast.setup(model, attention=attention, **common)
        ok = check(f"fast, attention {attention}", rec_ref, fast, prompt, scripts, suffix, runs_ref, vecs, p0_inside,
                   args.think) and ok
        fast.detach()
    print("PARITY PASS" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
