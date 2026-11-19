"""Parity of the fast engine against the reference engine on one model (GPU check before real runs).

    python -m grs.engine.parity --model Qwen/Qwen3-8B [--directions results/realenv_v6b/directions.npz]
    python -m grs.engine.parity --tiny               # CPU smoke run on a tiny random model

Both engines teacher-force the same tokens (a reference-sampled turn, a simulated tool result, a second turn) and
record the next-token log-probs at every generated position. Six runs share one batch: conditions none, d+4 and
rand1+4 (v6 cond_vec: sign * dose * S * unit direction), each steered from the last prompt token (prompt steering) and
from a position inside turn 1 (so turn-1 positions before and after p0 are both checked, in decode; turn 2 is read
after the tool result, all after p0). Compared per position: the log-prob of the actual next token, top-1 agreement,
and the overlap of the top-20 sets (plus the max abs diff over the reference's top 20, for information).
Exit 1 if the max abs log-prob diff of the actual tokens is above 0.05 or top-1 disagrees at more than 1% of positions.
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


class Recorder:
    """Per run key: for each generated position, (turn, index, log-prob of the forced token, top-20 ids, values)."""

    def __init__(self, scripts):
        self.scripts, self.rows = scripts, {}

    def __call__(self, run, lp):
        turn, idx = len(run.turns), len(run.partial)
        token = self.scripts[turn][idx]
        top = lp.float().topk(20)
        self.rows.setdefault(run.key, []).append(
            (turn, idx, float(lp[token]), top.indices.cpu().numpy(), top.values.cpu().numpy()))


def compare(ref, fast, n_prompt, runs):
    """Rows of (run, position class, n, max |dlp| actual token, top-1 agree, top-20 overlap, max |dlp| ref top-20)."""
    out, all_lp, all_top1 = [], [], []
    p0 = {r.key: r.p0 for r in runs}
    for key in ref.rows:
        a, b = ref.rows[key], fast.rows[key]
        assert len(a) == len(b), key
        groups = {}
        for (ta, ia, lpa, ida, va), (tb, ib, lpb, idb, vb) in zip(a, b):
            assert (ta, ia) == (tb, ib), key
            read = n_prompt + ia - 1                    # the last token read before this prediction
            cls = "turn2 (after tool)" if ta == 1 else ("turn1 before p0" if read < p0[key] else "turn1 after p0")
            g = groups.setdefault(cls, dict(lp=[], top1=[], overlap=[], top20=[]))
            g["lp"].append(abs(lpa - lpb))
            g["top1"].append(ida[0] == idb[0])
            g["overlap"].append(len(set(ida) & set(idb)) / 20)
            fb = dict(zip(idb.tolist(), vb.tolist()))
            common = [abs(va[k] - fb[t]) for k, t in enumerate(ida.tolist()) if t in fb]
            g["top20"].append(max(common) if common else float("nan"))
        for cls, g in sorted(groups.items()):
            out.append((key, cls, len(g["lp"]), max(g["lp"]), float(np.mean(g["top1"])), float(np.mean(g["overlap"])),
                        float(np.nanmax(g["top20"]))))
            all_lp += g["lp"]
            all_top1 += g["top1"]
    return out, max(all_lp), 1.0 - float(np.mean(all_top1))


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
    print(f"model {args.model if not args.tiny else 'tiny'} | hybrid {fast.hybrid} | fast slots {fast.slots} | "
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
    rec_ref, rec_fast = Recorder(scripts), Recorder(scripts)
    ref.record, fast.record = rec_ref, rec_fast
    runs_ref = make_runs(prompt, args.think, vecs, p0_inside)
    runs_fast = make_runs(prompt, args.think, vecs, p0_inside)
    drive(ref, runs_ref, scripts, suffix)
    drive(fast, runs_fast, scripts, suffix)
    ref.record = fast.record = False

    rows, max_lp, top1_dis = compare(rec_ref, rec_fast, len(prompt), runs_ref)
    print(f"\n{'run':22s} {'positions':20s} {'n':>4s} {'max|dlp| tok':>13s} {'top1 agree':>11s} "
          f"{'top20 overlap':>14s} {'max|dlp| top20':>15s}")
    for key, cls, n, lp, t1, ov, t20 in rows:
        print(f"{key:22s} {cls:20s} {n:4d} {lp:13.4g} {t1:11.3f} {ov:14.3f} {t20:15.4g}")
    print(f"\nall positions: max abs log-prob diff of the actual token {max_lp:.4g} (limit {MAX_LP_DIFF}); "
          f"top-1 disagreement {100 * top1_dis:.2f}% (limit {100 * MAX_TOP1_DISAGREE:.0f}%)")
    print(f"fast engine stats: {fast.stats}")
    ok = max_lp <= MAX_LP_DIFF and top1_dis <= MAX_TOP1_DISAGREE
    print("PARITY PASS" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
