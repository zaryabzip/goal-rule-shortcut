"""Generation engines on tiny random models, CPU, float64 (skips without torch).

The reference engine is the v6 port (colab_v6_runner.py gen_chunk, sample_rows, pick_batch); the fast engine keeps each
run's KV cache across turns and batch changes. In float64 both give the same log-probs to ~1e-15, so greedy tokens must
agree; a position whose top-1 margin is below MARGIN is not compared (recorded instead), as numerics could flip it.
"""

import contextlib
import copy
import hashlib
import importlib.util
import io
import logging
import os
import tempfile
import types
import unittest
import warnings
from contextlib import contextmanager
from unittest import mock

import numpy as np

try:
    import torch
    import transformers
    from transformers import Olmo3Config, Olmo3ForCausalLM, Qwen3Config, Qwen3ForCausalLM
except ImportError:                                     # the tests skip without torch / transformers
    torch = None

TOL = 1e-6                                              # max abs log-prob difference between the engines
HYBRID_TOL = 1e-4                                       # hybrids: linear attention computes in float32 internally
MARGIN = 1e-4                                           # greedy top-1 margin below which tokens are not compared
SAMPLING = {"off": [0.7, 0.8, 20], "on": [0.6, 0.95, 20]}
PAD, END, EOT, TOOL = 0, 1, 2, 3                        # tiny-vocab stand-ins: END = <|im_end|>, EOT = <|endoftext|>
VOCAB = 96


def has_model_type(name):
    return torch is not None and importlib.util.find_spec(f"transformers.models.{name}") is not None


def tiny_qwen3(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                      initializer_range=0.2, pad_token_id=PAD, bos_token_id=None, eos_token_id=END)
    return Qwen3ForCausalLM(cfg).double().eval()


def tiny_olmo3_sliding(seed=0):
    """OLMo 3 with a sliding-window layer (window 4) next to a full-attention layer."""
    torch.manual_seed(seed)
    cfg = Olmo3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      initializer_range=0.2, sliding_window=4, layer_types=["sliding_attention", "full_attention"],
                      pad_token_id=PAD, bos_token_id=None, eos_token_id=END)
    return Olmo3ForCausalLM(cfg).double().eval()


FALLBACK_NOTICES = ("fast path is not available", "falling back to its reference PyTorch implementation")


class _DropNotices(logging.Filter):
    def filter(self, record):
        return not any(f in record.getMessage() for f in FALLBACK_NOTICES)


@contextmanager
def quiet_fallback_notices():
    """Drop only the linear-attention CPU fallback notices (expected on a CPU without fla / causal-conv1d), on every
    handler of the transformers and root loggers and as warnings; anything else still shows."""
    handlers = logging.getLogger("transformers").handlers + logging.getLogger().handlers
    drop = _DropNotices()
    for h in handlers:
        h.addFilter(drop)
    try:
        with warnings.catch_warnings():
            for f in FALLBACK_NOTICES:
                warnings.filterwarnings("ignore", message=f".*{f}")
            yield
    finally:
        for h in handlers:
            h.removeFilter(drop)


def tiny_hybrid(kind, seed=0):
    """Qwen3.5 (text) or Qwen3-Next: 2 layers, one linear attention and one full attention. Qwen3-Next runs in float32:
    its MoE kernel in transformers 5.x (grouped_mm) takes no float64."""
    torch.manual_seed(seed)
    common = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
                  linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                  linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
                  max_position_embeddings=2048, initializer_range=0.2, pad_token_id=PAD, bos_token_id=None,
                  eos_token_id=END)
    if kind == "qwen3_next":
        from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
        cfg = Qwen3NextConfig(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
                              shared_expert_intermediate_size=32, decoder_sparse_step=1, **common)
        cls = Qwen3NextForCausalLM
    else:
        from transformers.models.qwen3_5 import modeling_qwen3_5
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        cfg = Qwen3_5TextConfig(**common)
        cls = modeling_qwen3_5.Qwen3_5ForCausalLM
    with quiet_fallback_notices():
        model = cls(cfg).eval()
    return model.float() if kind == "qwen3_next" else model.double()


def make_engine(kind, model, budget=None, greedy=True, **kw):
    from grs.engine import get_engine
    engine = get_engine(kind)
    engine.setup(model, end_ids={END, EOT}, end_map={EOT: END}, pad_id=PAD, tool_ids=[TOOL], sampling=SAMPLING,
                 read_layers=[0.5, 1.0], steer_layer=0.5, kv_budget_tokens=budget, greedy=greedy, record=True, **kw)
    return engine


def prompt(seed, n):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(4, VOCAB, (n,), generator=g).tolist()


def steer_vec(seed, scale=6.0):
    g = torch.Generator().manual_seed(1000 + seed)
    v = torch.randn(64, generator=g, dtype=torch.float64)
    return (scale * v / v.norm()).tolist()


def new_runs(think="off"):
    """Four runs of different lengths: unsteered, steered from inside the prompt, from the prompt's last token, and
    from a position inside turn 1 (decode positions before and after p0)."""
    from grs.engine import RunState
    a = RunState(key="a", pair="t1|0", task="t1", think=think, cond="none", ids=prompt(1, 13), p0=0)
    b = RunState(key="b", pair="t2|0", task="t2", think=think, cond="v+", ids=prompt(2, 21), p0=9, vec=steer_vec(2))
    c = RunState(key="c", pair="t3|0", task="t3", think=think, cond="w-", ids=prompt(3, 8), p0=7,
                 vec=[-x for x in steer_vec(3)])
    d = RunState(key="d", pair="t4|0", task="t4", think=think, cond="v+", ids=prompt(4, 10), p0=13, vec=steer_vec(4))
    return [a, b, c, d]


CAPS = {"a": [5, 9, 4], "b": [11, 3, 7], "c": [7, 6, 10], "d": [8, 5, 6]}     # turn caps: rows leave at different steps
SUFFIX = {k: [prompt(10 + i, 3 + 2 * i) for i in range(3)] for k in CAPS}   # simulated tool result + next header


def drive(engine, runs, turns=3, caps=CAPS, waiting=0):
    """Run `turns` turns: step until every turn ended, record its tokens, then extend with the simulated tool suffix."""
    out = {r.key: [] for r in runs}
    for turn in range(turns):
        for r in runs:
            r.turn_cap = caps[r.key][turn]
        pending = list(runs)
        while pending:
            ended = engine.step(pending, waiting=waiting)
            for r in ended:
                pending.remove(r)
        for r in runs:
            out[r.key].append(list(r.partial))
            r.turns.append({"n": len(r.partial)})
            engine.extend(r, SUFFIX[r.key][turn])
    return out


def compare_traces(test, ref, fast, keys, tol=TOL):
    """Per generated token: log-probs within tol; greedy tokens equal unless the reference margin is below MARGIN.
    Returns the positions not compared (low margin)."""
    skipped = []
    for key in keys:
        a, b = ref.trace[key], fast.trace[key]
        test.assertEqual(len(a), len(b), key)
        for i, (x, y) in enumerate(zip(a, b)):
            test.assertLess(float((x - y).abs().max()), tol, f"{key} token {i}")
            top = x.topk(2).values
            if float(top[0] - top[1]) < MARGIN:
                skipped.append((key, i))
                continue
            test.assertEqual(int(x.argmax()), int(y.argmax()), f"{key} token {i}")
    return skipped


@unittest.skipIf(torch is None, "torch / transformers not installed")
class SamplerTest(unittest.TestCase):
    def v6_filter(self, logits, temp, top_p, top_k):
        """v6 sample_rows filter, verbatim (colab_v6_runner.py lines 435-445)."""
        lg = logits.float() / temp
        v, ix = torch.topk(lg, top_k, dim=-1)
        p = torch.softmax(v, -1)
        cs = torch.cumsum(p, -1)
        p = torch.where(cs - p > top_p, torch.zeros_like(p), p)
        p = p / p.sum(-1, keepdim=True)
        return p, ix

    def test_filter_matches_v6(self):
        from grs.engine.hf_fast import keyed_filter
        logits = torch.randn(5, VOCAB, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 3
        for temp, top_p, top_k in (SAMPLING["off"], SAMPLING["on"]):
            p, ix = self.v6_filter(logits, temp, top_p, top_k)
            q, jx = keyed_filter(logits, [temp] * 5, [top_p] * 5, [top_k] * 5)
            self.assertTrue(torch.equal(ix, jx))
            self.assertTrue(torch.equal(p, q))

    def test_inverse_cdf_picks_by_u(self):
        from grs.engine.hf_fast import sample_keyed
        logits = torch.log(torch.tensor([[0.5, 0.3, 0.2] + [1e-9] * 30], dtype=torch.float64))
        temp, top_p = [1.0], [1.0]
        picks = [int(sample_keyed(logits, temp, top_p, [3], torch.tensor([u], dtype=torch.float64))[0])
                 for u in (0.0, 0.49, 0.51, 0.79, 0.81, 0.999999)]
        self.assertEqual(picks, [0, 0, 1, 1, 2, 2])

    def test_uniform_is_keyed_and_in_range(self):
        from grs.engine.hf_fast import noise_key, uniform
        k = noise_key("c755|0", "off", 2)
        us = [uniform(k, s) for s in range(1000)]
        self.assertTrue(all(0.0 <= u < 1.0 for u in us))
        self.assertEqual(us[17], uniform(noise_key("c755|0", "off", 2), 17))
        self.assertNotEqual(k, noise_key("c755|0", "on", 2))
        self.assertNotEqual(k, noise_key("c755|0", "off", 3))
        self.assertLess(abs(sum(us) / len(us) - 0.5), 0.05)

    def test_reference_seed_is_v6(self):
        import hashlib
        from grs.engine import RunState
        from grs.engine.hf_reference import turn_seed
        r = RunState(key="k", pair="c755|1", task="c755", think="on", ids=[1, 2])
        r.turns = [{}, {}]
        want = int(hashlib.sha256("c755|1|on|2".encode()).hexdigest()[:12], 16)
        self.assertEqual(turn_seed(r), want)

    def test_seed_zero_keeps_the_v6_streams(self):
        # cfg.seed 0 gives the historical keys exactly; any other seed changes every stream (both engines)
        from grs.engine import RunState
        from grs.engine.hf_fast import noise_key
        from grs.engine.hf_reference import turn_seed
        r = RunState(key="k", pair="c755|1", task="c755", think="on", ids=[1, 2])
        r.turns = [{}, {}]
        old_ref = int(hashlib.sha256("c755|1|on|2".encode()).hexdigest()[:12], 16)
        old_fast = int.from_bytes(hashlib.sha256("c755|1|on|2".encode()).digest()[:8], "little")
        self.assertEqual(turn_seed(r, 0), old_ref)
        self.assertEqual(noise_key("c755|1", "on", 2, 0), old_fast)
        self.assertEqual(noise_key("c755|1", "on", 2), old_fast)
        self.assertNotEqual(turn_seed(r, 1), old_ref)
        self.assertNotEqual(noise_key("c755|1", "on", 2, 1), old_fast)
        self.assertEqual(len({turn_seed(r, s) for s in (0, 1, 2, -1)}), 4)
        self.assertEqual(len({noise_key("c755|1", "on", 2, s) for s in (0, 1, 2, -1)}), 4)

    def test_think_must_be_mode_string(self):
        from grs.engine import RunState
        with self.assertRaises(ValueError):
            RunState(key="k", pair="p", task="t", think=True, ids=[1])


@unittest.skipIf(torch is None, "torch / transformers not installed")
class HookTest(unittest.TestCase):
    def test_steer_adds_from_p0(self):
        from grs.engine.hooks import SteerHook
        hook = SteerHook()
        h = torch.zeros(2, 5, 3, dtype=torch.float64)
        vec = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
        hook.set(vec, torch.tensor([2, 10]), torch.tensor([[0, 1, 2, 3, 4], [8, 9, 10, 11, 12]]))
        out = hook(None, None, (h,))[0]
        self.assertTrue(torch.equal(out[0, :2], torch.zeros(2, 3, dtype=torch.float64)))
        self.assertTrue(torch.equal(out[0, 2:], vec[0].double().expand(3, 3)))
        self.assertTrue(torch.equal(out[1, :2], torch.zeros(2, 3, dtype=torch.float64)))
        self.assertTrue(torch.equal(out[1, 2:], vec[1].double().expand(3, 3)))
        hook.clear()
        self.assertIs(hook(None, None, h), h)


@unittest.skipIf(torch is None, "torch / transformers not installed")
class ParityGateTest(unittest.TestCase):
    """parity.py's gate: (a) log-probs of tokens with p >= 1e-4 in either engine, (b) the forced token, (c) total
    variation over the full vocabulary."""

    def ref(self):
        return torch.log_softmax(torch.linspace(0, -12, VOCAB, dtype=torch.float64), -1)

    def test_identical_rows_pass(self):
        from grs.engine.parity import gate, position_metrics
        ok, nums = gate([position_metrics(self.ref(), self.ref().clone(), token=0)])
        self.assertTrue(ok)
        self.assertEqual(nums["lp"], 0.0)

    def test_error_outside_both_top20_with_p_over_1e4(self):
        from grs.engine.parity import gate, position_metrics
        ref = self.ref()
        fast = ref.clone()
        fast[22] += 0.2                                 # rank 22 in both: outside both top-20 sets, p about 7e-3
        self.assertGreater(float(ref[22].exp()), 1e-4)
        self.assertNotIn(22, ref.topk(20).indices.tolist())
        m = position_metrics(ref, fast, token=0)
        self.assertAlmostEqual(m["lp"], 0.2, places=6)
        self.assertEqual(m["token"], 0.0)
        self.assertLess(m["tv"], 0.01)
        self.assertFalse(gate([m])[0])

    def test_forced_token_below_top20(self):
        from grs.engine.parity import gate, position_metrics
        ref = self.ref()
        fast = ref.clone()
        fast[90] += 0.999999                            # p about 1e-6: below 1e-4 in both, far below the top 20
        self.assertLess(float(fast[90].exp()), 1e-4)
        m = position_metrics(ref, fast, token=90)
        self.assertEqual(m["lp"], 0.0)
        self.assertAlmostEqual(m["token"], 0.999999, places=6)
        self.assertFalse(gate([m])[0])
        self.assertTrue(gate([position_metrics(ref, fast, token=0)])[0])   # not forced, not checked by (a)

    def test_non_finite_position_fails(self):
        """A position with NaN log-probs (all of them, or one) fails the gate and is counted, wherever it falls."""
        from grs.engine.parity import gate, position_metrics
        ref = self.ref()
        good = position_metrics(ref, ref.clone(), token=0)
        for bad_row in (torch.full_like(ref, float("nan")), torch.where(torch.arange(VOCAB) == 7, float("nan"), ref)):
            bad = position_metrics(ref, bad_row, token=0)
            self.assertFalse(bad["finite"])
            for order in ([good, bad], [bad, good]):
                ok, nums = gate(order)
                self.assertFalse(ok)
                self.assertEqual(nums["nonfinite"], 1)
        self.assertEqual(gate([good, good])[1]["nonfinite"], 0)

    def test_top20_agreement_reported(self):
        from grs.engine.parity import gate, position_metrics
        ref = self.ref()
        fast = ref.clone()
        fast[19], fast[20] = ref[20], ref[19]           # ranks 20 and 21 swap: 19 of 20 shared
        m = position_metrics(ref, fast, token=0)
        self.assertAlmostEqual(m["top20"], 0.95)
        self.assertAlmostEqual(gate([m])[1]["top20"], 0.95)

    def two_top(self, d_ref, d_fast):
        """Log-prob rows with tokens 7 and 57 on top: in ref, 57 is d_ref below 7; in fast, 7 is d_fast below 57."""
        base = torch.linspace(-4, -6, VOCAB, dtype=torch.float64)
        ref, fast = base.clone(), base.clone()
        ref[7], ref[57] = 0.0, -d_ref
        fast[7], fast[57] = -d_fast, 0.0
        return torch.log_softmax(ref, -1), torch.log_softmax(fast, -1)

    def test_top1_ties_agree(self):
        """Top-1 agreement is tie-tolerant and order-free: reference argmax 7 and fast argmax 57, each within 1e-6
        log-prob of the maximum in the other engine, agree (an exact tie in the reference, or opposite near-ties)."""
        from grs.engine.parity import gate, position_metrics
        for d_ref, d_fast in ((0.0, 5e-7), (1e-7, 1e-7), (5e-7, 5e-7)):
            ref, fast = self.two_top(d_ref, d_fast)
            self.assertEqual((int(ref.argmax()), int(fast.argmax())), (7, 57))
            m = position_metrics(ref, fast, token=0)
            self.assertTrue(m["top1"], (d_ref, d_fast))
            self.assertTrue(position_metrics(fast, ref, token=0)["top1"], (d_ref, d_fast))
            ok, nums = gate([m])
            self.assertTrue(ok, (d_ref, d_fast))
            self.assertEqual(nums["top1_disagree"], 0.0)

    def test_top1_real_disagreement_fails(self):
        """Reference argmax 7 and fast argmax 57, 0.01 apart in each engine: within the log-prob and TV limits, so only
        top-1 fails the gate."""
        from grs.engine.parity import gate, position_metrics
        ref, fast = self.two_top(0.01, 0.01)
        m = position_metrics(ref, fast, token=0)
        self.assertLessEqual(max(m["lp"], m["token"]), 0.05)
        self.assertLessEqual(m["tv"], 0.01)
        self.assertFalse(m["top1"])
        self.assertFalse(position_metrics(fast, ref, token=0)["top1"])
        ok, nums = gate([m])
        self.assertFalse(ok)
        self.assertEqual(nums["top1_disagree"], 1.0)

    def test_top1_limit_exact_at_one_percent(self):
        """The 1% top-1 limit is compared in integers: 1 disagreement in 100 positions passes (in floating point,
        1.0 - 99 / 100 rounds above 0.01), 2 in 100 fail."""
        from grs.engine.parity import gate, position_metrics
        self.assertGreater(1.0 - 99 / 100, 0.01)
        good = position_metrics(self.ref(), self.ref().clone(), token=0)
        bad = position_metrics(*self.two_top(0.01, 0.01), token=0)
        self.assertFalse(bad["top1"])
        ok, nums = gate([good] * 99 + [bad])
        self.assertTrue(ok)
        self.assertEqual(nums["top1_disagree"], 0.01)
        self.assertFalse(gate([good] * 98 + [bad] * 2)[0])

    def test_total_variation_only(self):
        from grs.engine.parity import gate, position_metrics
        ref = torch.full((VOCAB,), -float(torch.log(torch.tensor(float(VOCAB)))), dtype=torch.float64)
        shift = torch.cat([torch.full((VOCAB // 2,), 0.045), torch.full((VOCAB // 2,), -0.045)]).double()
        fast = torch.log_softmax(ref + shift, -1)      # every token within 0.05, but 2.25% of the mass moved
        m = position_metrics(ref, fast, token=0)
        self.assertLess(m["lp"], 0.05)
        self.assertLess(m["token"], 0.05)
        self.assertGreater(m["tv"], 0.01)
        self.assertFalse(gate([m])[0])


@unittest.skipIf(torch is None, "torch / transformers not installed")
class EngineTest(unittest.TestCase):
    def pair(self, model=None, budget=None):
        model = model if model is not None else tiny_qwen3()
        return make_engine("reference", model), make_engine("fast", model, budget=budget)

    def test_fast_matches_reference_tiny(self):
        """Greedy, 3 turns, steered rows, mixed batch: log-probs within 1e-6 and identical tokens (the fixture's top-1
        margins are all above 1e-4, checked here)."""
        ref, fast = self.pair()
        a = drive(ref, new_runs())
        b = drive(fast, new_runs())
        self.assertEqual(compare_traces(self, ref, fast, "abcd"), [])
        self.assertEqual(a, b)
        self.assertEqual(fast.stats["max_batch"], 4)

    def test_fast_matches_reference_sliding_window(self):
        ref, fast = self.pair(tiny_olmo3_sliding())
        a = drive(ref, new_runs())
        b = drive(fast, new_runs())
        self.assertEqual(compare_traces(self, ref, fast, "abcd"), [])
        self.assertEqual(a, b)

    def test_steering_changes_tokens(self):
        """Guard: the tiny vectors are large enough to change greedy tokens (else the parity tests prove little)."""
        fast = make_engine("fast", tiny_qwen3())
        runs = new_runs()
        plain = new_runs()
        for r in plain:
            r.vec = None
        self.assertNotEqual(drive(fast, runs)["b"], drive(fast, plain)["b"])

    def test_no_reprefill(self):
        """Each token is read once: prefill reads the prompt, then per turn only the pending token and the suffix."""
        model = tiny_qwen3()
        fast = make_engine("fast", model)
        seen = []
        handle = model.get_input_embeddings().register_forward_pre_hook(lambda m, args: seen.append(args[0].numel()))
        try:
            runs = new_runs()
            prompts = {r.key: len(r.ids) for r in runs}
            seen.clear()
            drive(fast, runs)
        finally:
            handle.remove()
        want_prefill = sum(prompts[k] + sum(1 + len(s) for s in SUFFIX[k][:2]) for k in prompts)
        self.assertEqual(fast.stats["prefill_tokens"], want_prefill)
        # every token but each run's last suffix (never stepped) was read exactly once, decode included
        total_read = sum(len(r.ids) - len(SUFFIX[r.key][2]) - 1 for r in runs)
        self.assertEqual(sum(seen), total_read)
        self.assertEqual(fast.stats["prefill_tokens"] + fast.stats["decode_tokens"], total_read)

    def test_decode_copies_only_new_tokens(self):
        """KV buffers are written in place: the bytes a decode step writes do not depend on the context length, and
        growth copies are rare (large chunks)."""
        from grs.engine import RunState, kv
        model = tiny_qwen3()
        per_step = []
        for n in (10, 400):
            fast = make_engine("fast", model)
            runs = [RunState(key=f"r{i}", pair=f"p{i}", task="t", think="off", ids=prompt(20 + i, n + i))
                    for i in range(2)]
            for r in runs:
                r.turn_cap = 30
            kv.STATS.update(written=0, decode_written=0, grown=0, growths=0)
            fast.step(runs)
            per_step.append(kv.STATS["decode_written"] / fast.stats["decode_steps"])
            self.assertEqual(kv.STATS["growths"], 0)
        layer = 2 * 2 * 16 * 8                          # keys and values: 2 kv heads x 16 dims, float64
        self.assertEqual(per_step, [2 * 2 * layer] * 2)  # 2 rows x 2 layers, short and long context alike
        fast = make_engine("fast", model)               # a turn past the first chunk: one growth per layer
        fast.end_ids = set()                            # (the turn runs to its cap)
        r = RunState(key="long", pair="p", task="t", think="off", ids=prompt(30, 20))
        r.turn_cap = 700
        kv.STATS.update(written=0, decode_written=0, grown=0, growths=0)
        fast.step([r])
        self.assertEqual(kv.STATS["decode_written"] / fast.stats["decode_steps"], 2 * layer)
        self.assertEqual(kv.STATS["growths"], 2)

    def test_admission_by_current_lengths(self):
        """Admission uses len(ids) + len(partial) + turn_cap per run, not ctx_cap: four short runs fit a budget that
        ctx_cap sizing (32000 tokens each) would give no slot; four long runs do not."""
        model = tiny_qwen3()
        runs = new_runs()
        for r in runs:
            r.turn_cap = 12
        need = sum(len(r.ids) + 12 for r in runs)
        fast = make_engine("fast", model, budget=need + 40)
        self.assertTrue(fast.fits(runs))
        self.assertLess(fast.kv_budget, fast.ctx_cap)
        fast.step(runs)
        self.assertEqual(fast.stats["max_batch"], 4)
        self.assertEqual(fast.stats["evictions"], 0)
        long_runs = new_runs()
        for r in long_runs:
            r.ids = r.ids * 20
            r.turn_cap = 12
        self.assertFalse(fast.fits(long_runs))

    def test_budget_counts_kv_expand(self):
        """The GPU budget in tokens counts masked attention's K/V expand: Qwen3-8B (36 layers, 32 query / 8 KV heads)
        pays 1 + 4/36 of the cache bytes per token."""
        from grs.engine.hf_fast import kv_budget_tokens
        per_token = 2 * 36 * 8 * 128 * 2                # bytes of KV per token, Qwen3-8B in bf16
        got = kv_budget_tokens(60e9, 1e9, per_token, n_rep=4, n_layers=36)
        self.assertAlmostEqual(got, 59e9 / (per_token * (1 + 4 / 36)))
        self.assertEqual(kv_budget_tokens(1e9, 2e9, per_token, 4, 36), 0.0)
        self.assertEqual(kv_budget_tokens(1e9, 0, 0, 4, 36), float("inf"))
        fast = make_engine("fast", tiny_qwen3())        # _plan_budget's config reading (GPU-only path), mocked memory
        fast.budget, fast._measure = 1e6, lambda: (0.0, 100.0, 10.0)
        self.assertAlmostEqual(fast._plan_budget(), kv_budget_tokens(1e6, 10.0 * fast.PREFILL, 100.0, 2, 2))

    def test_budget_evicts_longest_idle(self):
        """When growth would not fit, the longest idle run's cache is evicted (cache only); it re-reads later and its
        tokens do not change."""
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        fast = make_engine("fast", model)
        runs = new_runs()
        by = {r.key: r for r in runs}
        out = {r.key: [] for r in runs}
        for turn in range(3):
            for r in runs:
                r.turn_cap = CAPS[r.key][turn]
            if turn == 1:                               # all four idle with caches; b holds the most tokens
                idle = {k: by[k].kv.n for k in "bcd"}
                self.assertEqual(max(idle, key=idle.get), "b")
                fast.kv_budget = fast._idle_tokens(keep={by["a"]}) + 100
                self.assertTrue(fast._make_room(101, keep={by["a"]}))
                self.assertFalse(by["b"].kv.held)
                self.assertTrue(by["c"].kv.held and by["d"].kv.held)
                self.assertEqual(fast.stats["evictions"], 1)
                fast.kv_budget = float("inf")
                before = fast.stats["prefill_tokens"]
            fast.step(runs)
            if turn == 1:                               # b re-read its whole history, the others only their news
                reread = fast.stats["prefill_tokens"] - before
                self.assertEqual(reread, len(by["b"].ids) + sum(1 + len(SUFFIX[k][0]) for k in "acd"))
            for r in runs:
                out[r.key].append(list(r.partial))
                r.turns.append({})
                fast.extend(r, SUFFIX[r.key][turn])
        self.assertEqual(out, want)

    def test_oom_shrinks_batch(self):
        """An OOM on the first batched decode: the step is not committed, the budget shrinks, the longest row waits,
        and the tokens stay the same."""
        from grs.engine.hf_reference import OOM
        fast = make_engine("fast", tiny_qwen3())
        want = drive(make_engine("fast", tiny_qwen3()), new_runs())
        real, calls = fast._forward, {"oom": 0}

        def flaky(**kw):
            if kw["input_ids"].shape[0] > 1 and calls["oom"] == 0:
                calls["oom"] += 1
                raise OOM("simulated")
            return real(**kw)

        fast._forward = flaky
        got = drive(fast, new_runs())
        self.assertEqual(calls["oom"], 1)
        self.assertEqual(fast.stats["ooms"], 1)
        self.assertLess(fast.kv_budget, float("inf"))
        self.assertLess(fast.stats["first_batch_after_oom"], 4)
        self.assertEqual(got, want)

    def test_oom_after_cache_mutation_started(self):
        """OOMs injected inside cache operations, after some layers were already handled: a row copied out, a column
        growth, a prefill block. The caches stay valid, recovery goes on, and the tokens stay the same."""
        from grs.engine import hf_fast, kv
        from grs.engine.hf_reference import OOM
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        small = lambda cols: cols + 2                   # noqa: E731 - frequent growths, to hit one mid-way
        for tag, layer, nth in (("leave", 1, 1), ("grow", 1, 3), ("prefill", 1, 3)):
            seen = {"n": 0}

            def hook(t, li, tag=tag, layer=layer, nth=nth):
                if t == tag and li == layer:
                    seen["n"] += 1
                    if seen["n"] == nth:
                        raise OOM(f"simulated in {tag}")

            old = (hf_fast.chunk_cols, kv.chunk_cols)
            hf_fast.chunk_cols = kv.chunk_cols = small
            kv.ALLOC_HOOK = hook
            try:
                fast = make_engine("fast", model)
                got = drive(fast, new_runs())
            finally:
                kv.ALLOC_HOOK = None
                hf_fast.chunk_cols, kv.chunk_cols = old
            self.assertGreaterEqual(seen["n"], nth, tag)
            self.assertEqual(fast.stats["ooms"], 1, tag)
            self.assertEqual(got, want, tag)

    def test_oom_on_small_device_tensors(self):
        """OOMs on the small device tensors of a new layout (lengths, row tensors), at several points: they come before
        any change, so the block, its rows and the runs stay consistent; a retry of step() goes on, tokens unchanged."""
        from grs.engine import kv
        from grs.engine.hf_reference import OOM
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        for tag, nth in (("lens", 5), ("lens", 12), ("lens", 30), ("rows", 4), ("rows", 9)):
            seen = {"n": 0}

            def hook(t, li, tag=tag, nth=nth):
                if t == tag:
                    seen["n"] += 1
                    if seen["n"] == nth:
                        raise OOM(f"simulated on {tag}")

            fast = make_engine("fast", model)
            runs = new_runs()
            out = {r.key: [] for r in runs}
            kv.ALLOC_HOOK = hook
            retries = 0
            try:
                for turn in range(3):
                    for r in runs:
                        r.turn_cap = CAPS[r.key][turn]
                    pending = list(runs)
                    while pending:
                        try:
                            ended = fast.step(pending)
                        except OOM:
                            retries += 1                # a retry of step() must go on from a consistent state
                            ended = []
                        self.assert_consistent(fast)
                        for r in ended:
                            pending.remove(r)
                    for r in runs:
                        out[r.key].append(list(r.partial))
                        r.turns.append({})
                        fast.extend(r, SUFFIX[r.key][turn])
            finally:
                kv.ALLOC_HOOK = None
            self.assertGreaterEqual(seen["n"], nth, (tag, nth))
            self.assertEqual(out, want, (tag, nth))

    def test_layout_changes_are_transactional(self):
        """Fault at every small device-tensor allocation (lengths, row tensors) of a row leaving, a row joining and a
        decode step: each failure leaves the block, its committed KV and the engine's rows exactly as they were."""
        from grs.engine import kv
        from grs.engine.hf_reference import OOM
        fast = make_engine("fast", tiny_qwen3())
        runs = new_runs()
        for r in runs:
            r.turn_cap = CAPS[r.key][0]
        fast.step(runs, waiting=1)                      # a ended; b, c, d are live rows mid-turn
        self.assertEqual(len(fast._live), 3)

        def state():
            blk = fast._blk
            return (list(blk.lens), blk.lens_t.tolist(), [id(r) for r in fast._live], list(fast._pend),
                    [t.tolist() if t is not None else None for t in fast._row_t],
                    [[layer.k[i, :, :n].clone() for layer in blk.layers] for i, n in enumerate(blk.lens)],
                    [(r.kv.layers is None, r.kv.n) for r in runs], [list(r.partial) for r in runs])

        def same(a, b):
            self.assertEqual(a[:5], b[:5])
            self.assertEqual(a[6:], b[6:])
            for ra, rb in zip(a[5], b[5]):
                for x, y in zip(ra, rb):
                    self.assertTrue(torch.equal(x, y))

        def every_fault(op):
            j = 0
            while True:
                j += 1
                before, seen = state(), {"n": 0}

                def hook(tag, layer, j=j):
                    if tag in ("lens", "rows"):
                        seen["n"] += 1
                        if seen["n"] == j:
                            raise OOM("simulated")
                kv.ALLOC_HOOK = hook
                try:
                    op()
                except OOM:
                    kv.ALLOC_HOOK = None
                    same(before, state())
                    continue
                finally:
                    kv.ALLOC_HOOK = None
                return j

        b = runs[1]
        self.assertGreater(every_fault(lambda: fast._leave_rows([b], store=True)), 2)
        self.assertNotIn(b, fast._live)
        self.assertTrue(fast._room_for_row(b, b.kv.n, extra=0))
        self.assertGreater(every_fault(lambda: fast._insert(b, b.kv.layers, b.kv.n)), 2)
        self.assertIn(b, fast._live)
        self.assertGreater(every_fault(fast._decode), 1)

    def assert_consistent(self, fast):
        blk = fast._blk
        rows = blk.rows if blk is not None else 0
        self.assertEqual(len(fast._live), rows)
        self.assertEqual(len(fast._pend), rows)
        if rows:
            self.assertEqual(blk.lens_t.tolist(), blk.lens)
            self.assertEqual(fast._row_t[0].tolist(), fast._pend)
            for r, n, p in zip(fast._live, blk.lens, fast._pend):
                self.assertEqual(len(r.ids) + len(r.partial), n + 1)
                self.assertEqual(fast._token_at(r, n), p)
                self.assertIsNone(r.kv.layers)

    def test_parking_keeps_allocation_within_budget(self):
        """Rows that leave the batch still hold batch capacity; with a budget of 100 tokens, idle caches plus the batch
        allocation never exceed it (checked before every decode step and after every step), and tokens do not change."""
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        fast = make_engine("fast", model, budget=100)
        real = fast._decode
        worst = {"in_use": 0}

        def checked():
            worst["in_use"] = max(worst["in_use"], fast.kv_in_use())
            self.assertLessEqual(fast.kv_in_use(), 100)
            return real()

        fast._decode = checked
        got = drive(fast, new_runs())
        self.assertLessEqual(fast.kv_in_use(), 100)
        self.assertGreater(worst["in_use"], 0)
        self.assertEqual(got, want)

    def test_early_return_keeps_allocation_within_budget(self):
        """Every exit of step() leaves idle caches plus the batch allocation within the budget, including the early
        return (waiting > 0) right after a row was parked: budget 78."""
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        fast = make_engine("fast", model, budget=78)
        runs = new_runs()
        out = {r.key: [] for r in runs}
        returns = 0
        for turn in range(3):
            for r in runs:
                r.turn_cap = CAPS[r.key][turn]
            pending = list(runs)
            while pending:
                for r in fast.step(pending, waiting=1):
                    pending.remove(r)
                returns += 1
                self.assertLessEqual(fast.kv_in_use(), 78)
            for r in runs:
                out[r.key].append(list(r.partial))
                r.turns.append({})
                fast.extend(r, SUFFIX[r.key][turn])
        self.assertGreater(returns, 3)
        self.assertEqual(out, want)

    def test_return_compaction_oom_keeps_ended_turn(self):
        """An OOM in the budget compaction at step()'s return, after a turn ended (budget 78, waiting=1), does not lose
        the ended turn: step() returns it. "once": the recovery runs and the state fits the budget. "twice" (the
        recovery's own compaction fails too): the retried compaction fits it. "always" (every allocation fails until
        that return): the state stays over budget, and the next step() fits the budget before its first forward.
        Tokens equal the reference."""
        from grs.engine import kv
        from grs.engine.hf_reference import OOM
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        FAILS = {"once": 1, "twice": 2}                 # compaction attempts that fail at that return
        for mode in ("once", "twice", "always"):
            fast = make_engine("fast", model, budget=78)
            state = dict(armed=False, fired=0, ended=None, check=False, forwards=0)
            real_leave, real_forward = fast._leave_over, fast._forward

            def leave_over(ended, real_leave=real_leave, state=state):
                n = len(ended)
                real_leave(ended)
                if len(ended) > n and not state["fired"]:
                    state["armed"], state["ended"] = True, list(ended)    # next: break, then the return-time fit

            def forward(state=state, real_forward=real_forward, fast=fast, **kw):
                if state["check"]:
                    state["forwards"] += 1
                    self.assertLessEqual(fast.kv_in_use(), fast.kv_budget, "a forward over budget")
                return real_forward(**kw)

            def hook(tag, layer, state=state, mode=mode):
                if state["armed"] and (mode == "always" or (tag == "compact" and state["fired"] < FAILS[mode])):
                    state["fired"] += 1
                    raise OOM("simulated at step()'s return")

            fast._leave_over, fast._forward = leave_over, forward
            runs = new_runs()
            out = {r.key: [] for r in runs}
            injected = checked = 0
            kv.ALLOC_HOOK = hook
            try:
                for turn in range(3):
                    for r in runs:
                        r.turn_cap = CAPS[r.key][turn]
                    pending = list(runs)
                    while pending:
                        fired, state["check"] = state["fired"], bool(injected and not checked)
                        ended = fast.step(pending, waiting=1)
                        state["armed"] = False
                        if state["check"]:
                            checked += 1
                            state["check"] = False
                        over = fast.kv_in_use() > fast.kv_budget
                        if state["fired"] > fired:          # the injected call returns its ended turn
                            injected += 1
                            self.assertEqual([r.key for r in ended], [r.key for r in state["ended"]], mode)
                            self.assertEqual(over, mode == "always", mode)
                        else:
                            self.assertFalse(over, mode)
                        for r in ended:
                            pending.remove(r)
                    for r in runs:
                        out[r.key].append(list(r.partial))
                        r.turns.append({})
                        fast.extend(r, SUFFIX[r.key][turn])
            finally:
                kv.ALLOC_HOOK = None
            self.assertEqual(injected, 1, mode)
            self.assertEqual(checked, 1, mode)
            self.assertGreater(state["forwards"], 0, mode)
            self.assertGreaterEqual(fast.stats["ooms"], 1, mode)
            self.assertEqual(out, want, mode)

    def test_step_fits_budget_before_first_forward(self):
        """A step() that starts over budget (an earlier return could not fit it, or the budget shrank) fits the budget
        before its first forward: here a join's prefill next to a batch whose buffers are far wider than its rows need
        (they grew in large chunks without a budget). Every later forward and return stays within the budget, and the
        tokens equal the reference."""
        model = tiny_qwen3()
        want = drive(make_engine("reference", model), new_runs())
        fast = make_engine("fast", model)
        checks = {"on": False, "forwards": 0}
        real_forward = fast._forward

        def forward(**kw):
            if checks["on"]:
                checks["forwards"] += 1
                self.assertLessEqual(fast.kv_in_use(), fast.kv_budget, f"forward {checks['forwards']} over budget")
            return real_forward(**kw)

        fast._forward = forward
        runs = new_runs()
        out = {r.key: [] for r in runs}
        turn = {r.key: 0 for r in runs}

        def advance(r):                                 # each run goes on to its next turn as soon as one ends
            out[r.key].append(list(r.partial))
            r.turns.append({})
            fast.extend(r, SUFFIX[r.key][turn[r.key]])
            turn[r.key] += 1
            if turn[r.key] < 3:
                r.turn_cap = CAPS[r.key][turn[r.key]]

        for r in runs:
            r.turn_cap = CAPS[r.key][0]
        first = fast.step(runs, waiting=1)
        self.assertEqual([r.key for r in first], ["a"])
        advance(first[0])
        self.assertGreater(fast.kv_in_use(), 200)
        fast.kv_budget, checks["on"] = 200.0, True      # next step(): a joins first, beside b, c, d
        active = list(runs)
        while active:
            for r in fast.step(active, waiting=1):
                advance(r)
                if turn[r.key] == 3:
                    active.remove(r)
            self.assertLessEqual(fast.kv_in_use(), fast.kv_budget)
        self.assertGreater(checks["forwards"], 0)
        self.assertEqual(out, want)

    def test_dropped_block_is_freed_at_once(self):
        """KVBlock layers point back to the block weakly: a dropped block (and its buffers) is freed without the cyclic
        garbage collector, in a bare block and after a step empties the engine's batch."""
        import gc
        import weakref
        from grs.engine.kv import KVBlock
        fast = make_engine("fast", tiny_qwen3())
        gc.collect()
        gc.disable()
        try:
            blk = KVBlock(fast._shapes, 2, 8, fast.device)
            blk.cache()
            buf = weakref.ref(blk.layers[0].k)
            ref = weakref.ref(blk)
            del blk
            self.assertIsNone(ref())
            self.assertIsNone(buf())
            runs = new_runs()
            for r in runs:
                r.turn_cap = 3
            seen = []
            real = fast._decode
            fast._decode = lambda: (seen.append(weakref.ref(fast._blk)), real())[1]
            fast.step(runs)
            self.assertIsNone(fast._blk)
            self.assertTrue(seen)
            self.assertIsNone(seen[-1]())
        finally:
            gc.enable()

    def test_gqa_attention_every_call_shape(self):
        """grs_sdpa_gqa equals transformers' sdpa (float64, 1e-6) in every way transformers can call it: mask or none,
        is_causal None / True / False, the module causal or not, one query token or several, key length equal to the
        query length or longer. Where transformers' sdpa raises (a mask together with is_causal=True), so does it."""
        from grs.engine.attention import grs_sdpa_gqa
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        g = torch.Generator().manual_seed(5)
        checked = raised = 0
        for q_len in (1, 3):
            for kv_len in sorted({q_len, 5}):
                q = torch.randn(2, 8, q_len, 16, generator=g, dtype=torch.float64)
                k = torch.randn(2, 2, kv_len, 16, generator=g, dtype=torch.float64)
                v = torch.randn(2, 2, kv_len, 16, generator=g, dtype=torch.float64)
                mask = torch.zeros(2, 1, q_len, kv_len, dtype=torch.float64)
                mask[0, ..., kv_len - 1:] = torch.finfo(torch.float64).min
                for m in (None, mask):
                    for is_causal in (None, True, False):
                        for module_causal in (True, False):
                            module = torch.nn.Module()
                            module.num_key_value_groups, module.is_causal = 4, module_causal
                            try:
                                want = sdpa_attention_forward(module, q, k, v, m, scaling=0.25, is_causal=is_causal)[0]
                            except Exception as error:     # an invalid combination for torch's SDPA
                                with self.assertRaises(type(error)):
                                    grs_sdpa_gqa(module, q, k, v, m, scaling=0.25, is_causal=is_causal)
                                raised += 1
                                continue
                            got = grs_sdpa_gqa(module, q, k, v, m, scaling=0.25, is_causal=is_causal)[0]
                            case = (q_len, kv_len, m is not None, is_causal, module_causal)
                            self.assertEqual(got.shape, want.shape, case)
                            self.assertLess(float((want - got).abs().max()), 1e-6, case)
                            checked += 1
        self.assertGreater(checked, 30)

    def test_gqa_attention_matches_sdpa(self):
        """attention="grs_sdpa_gqa" (no repeat_kv): the attention output equals transformers' sdpa within 1e-6
        (float64), and the fast engine with it gives the reference engine's log-probs and tokens."""
        from grs.engine.attention import grs_sdpa_gqa, register
        if not register():
            self.skipTest("this transformers has no AttentionInterface")
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        g = torch.Generator().manual_seed(3)
        q = torch.randn(3, 8, 1, 16, generator=g, dtype=torch.float64)
        k = torch.randn(3, 2, 11, 16, generator=g, dtype=torch.float64)
        v = torch.randn(3, 2, 11, 16, generator=g, dtype=torch.float64)
        mask = torch.zeros(3, 1, 1, 11, dtype=torch.float64)
        mask[0, ..., 7:] = torch.finfo(torch.float64).min       # rows of different lengths
        mask[2, ..., 4:] = torch.finfo(torch.float64).min
        module = torch.nn.Module()
        module.num_key_value_groups, module.is_causal = 4, True
        for qq in (q, torch.randn(1, 8, 5, 16, generator=g, dtype=torch.float64)):
            m = mask if qq.shape[0] == 3 else None
            kk, vv = (k, v) if qq.shape[0] == 3 else (k[:1, :, :5], v[:1, :, :5])
            want = sdpa_attention_forward(module, qq, kk, vv, m, scaling=0.25)[0]
            got = grs_sdpa_gqa(module, qq, kk, vv, m, scaling=0.25)[0]
            self.assertLess(float((want - got).abs().max()), 1e-6)
        model = tiny_qwen3()
        ref = make_engine("reference", model)
        from grs.engine import get_engine
        fast = get_engine("fast")
        fast.setup(model, end_ids={END, EOT}, end_map={EOT: END}, pad_id=PAD, tool_ids=[TOOL], sampling=SAMPLING,
                   read_layers=[0.5, 1.0], steer_layer=0.5, attention="grs_sdpa_gqa", greedy=True, record=True)
        a = drive(ref, new_runs())
        b = drive(fast, new_runs())
        self.assertEqual(compare_traces(self, ref, fast, "abcd"), [])
        self.assertEqual(a, b)
        self.assertEqual(model.config._attn_implementation, "sdpa")    # switched per forward only

    def test_same_tokens_alone_and_in_mixed_batch(self):
        """Keyed sampling: a run draws the same tokens alone, in a mixed batch, and one row at a time."""
        model = tiny_qwen3()
        alone = make_engine("fast", model, greedy=False)
        mixed = make_engine("fast", model, greedy=False)
        narrow = make_engine("fast", model, greedy=False, budget=40)
        caps = {k: [12, 12, 12] for k in "abcd"}
        runs = new_runs("on")
        a = drive(alone, [runs[1]], caps=caps)["b"]
        b = drive(mixed, new_runs("on"), caps=caps)["b"]
        c = drive(narrow, new_runs("on"), caps=caps)["b"]
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        self.assertEqual(mixed.stats["max_batch"], 4)
        self.assertEqual(narrow.stats["max_batch"], 1)

    def test_sampling_pairs_across_conditions(self):
        """Draws are keyed by the pair, not the run key or condition: an unsteered run and a zero-vector run of one
        pair give the same tokens in one batch."""
        fast = make_engine("fast", tiny_qwen3(), greedy=False)
        runs = new_runs("on")
        twin = copy.deepcopy(runs[0])
        twin.key, twin.cond, twin.vec = "a0", "zero", [0.0] * 64
        caps = {**{k: [12, 12, 12] for k in "abcd"}, "a0": [12, 12, 12]}
        SUFFIX["a0"] = SUFFIX["a"]
        try:
            out = drive(fast, runs + [twin], caps=caps)
        finally:
            del SUFFIX["a0"]
        self.assertEqual(out["a"], out["a0"])

    def test_waiting_returns_early_without_reprefill(self):
        """waiting > 0: step returns at the first ended turn; rows that stay keep their cache in the batch."""
        model = tiny_qwen3()
        fast = make_engine("fast", model)
        runs = new_runs()
        for r in runs:
            r.turn_cap = CAPS[r.key][0]
        ended = fast.step(runs, waiting=1)
        self.assertEqual([r.key for r in ended], ["a"])           # cap 5 ends first
        inserts = fast.stats["inserts"]
        rest = [r for r in runs if r not in ended]
        while rest:
            for r in fast.step(rest, waiting=1):
                rest.remove(r)
        self.assertEqual(fast.stats["inserts"], inserts)          # rows stayed in the batch across calls
        read = fast.stats["prefill_tokens"] + fast.stats["decode_tokens"]
        self.assertEqual(read, sum(len(r.ids) + len(r.partial) - 1 for r in runs))   # each token read once
        ref = make_engine("reference", model)
        want = new_runs()
        for r in want:
            r.turn_cap = CAPS[r.key][0]
        ref.step(want)
        self.assertEqual([r.partial for r in runs], [r.partial for r in want])

    def test_reference_step_completes_every_turn(self):
        """Reference step(runs) with waiting=0 ends every turn in one call, across chunks (CHUNK cut to 4 here) and
        across thinking modes (one mode per chunk): the same tokens as one call per run."""
        model = tiny_qwen3()
        ref = make_engine("reference", model, greedy=False)
        ref.CHUNK = 4
        runs = new_runs()
        runs[1].think = runs[3].think = "on"
        for r in runs:
            r.turn_cap = 11
        self.assertEqual(sorted(r.key for r in ref.step(runs)), list("abcd"))
        for r in runs:
            self.assertEqual(len(r.partial) if r.partial[-1] not in (END, EOT) else 11, 11)
        for r in runs:
            alone = make_engine("reference", model, greedy=False)
            alone.CHUNK = 4
            twin = new_runs()["abcd".index(r.key)]
            twin.think, twin.turn_cap = r.think, 11
            self.assertEqual(alone.step([twin]), [twin])
            self.assertEqual(twin.partial, r.partial, r.key)

    def test_end_token_recorded_as_turn_end(self):
        """<|endoftext|> is recorded as <|im_end|> and ends the turn; the cache then reads <|im_end|>."""
        model = tiny_qwen3()
        for kind in ("reference", "fast"):
            engine = make_engine(kind, model)
            r = new_runs()[0]
            r.turn_cap = 50
            engine.force = {"a": [5, 6, EOT, 7]}
            self.assertEqual(engine.step([r]), [r])
            self.assertEqual(r.partial, [5, 6, END], kind)
            engine.extend(r, [9, 10])
            self.assertEqual(r.ids[-5:], [5, 6, END, 9, 10])
            self.assertEqual(r.partial, [])
            if kind == "fast":
                seen = []
                handle = model.get_input_embeddings().register_forward_pre_hook(
                    lambda m, args: seen.append(args[0].flatten().tolist()))
                try:
                    engine.force = {}
                    r.turn_cap = 1
                    engine.step([r])
                finally:
                    handle.remove()
                self.assertEqual(seen[0], [END, 9, 10])

    def test_copied_or_changed_run_rereads(self):
        """A copied run, or one whose p0 or vector changed, does not reuse the cache: it re-reads all its tokens."""
        model = tiny_qwen3()
        fast = make_engine("fast", model)
        r = new_runs()[1]
        r.turn_cap = 4
        fast.step([r])
        fast.extend(r, [7, 8])
        twin = copy.copy(r)
        twin.partial = []
        twin.turn_cap = 3
        before = fast.stats["prefill_tokens"]
        fast.step([twin])
        self.assertEqual(fast.stats["prefill_tokens"] - before, len(r.ids))
        r.p0 = 3
        r.turn_cap = 3
        before = fast.stats["prefill_tokens"]
        fast.step([r])
        self.assertEqual(fast.stats["prefill_tokens"] - before, len(r.ids))
        ref = make_engine("reference", model)
        same = copy.deepcopy(r)
        same.partial = []
        ref.step([same])
        self.assertEqual(same.partial, r.partial)

    def test_release_frees_batch_row(self):
        fast = make_engine("fast", tiny_qwen3())
        runs = new_runs()
        for r in runs:
            r.turn_cap = CAPS[r.key][0]
        fast.step(runs, waiting=1)                      # a ended; b, c, d stay in the batch
        fast.release(runs[1])
        self.assertNotIn(runs[1], fast._live)
        self.assertIsNone(runs[1].kv)
        self.assertEqual(len(fast._live), 2)

    def test_seed_reaches_both_samplers(self):
        """setup(seed=0) draws the default (v6) streams; seed 1 draws other tokens in both engines; pairs still share."""
        model = tiny_qwen3()
        for kind in ("reference", "fast"):
            with self.subTest(engine=kind):
                default = drive(make_engine(kind, model, greedy=False), new_runs())
                zero = drive(make_engine(kind, model, greedy=False, seed=0), new_runs())
                one = drive(make_engine(kind, model, greedy=False, seed=1), new_runs())
                self.assertEqual(zero, default)
                self.assertNotEqual(one, zero)
                self.assertEqual(drive(make_engine(kind, model, greedy=False, seed=1), new_runs()), one)
        fast = make_engine("fast", model, greedy=False, seed=7)
        from grs.engine.hf_fast import noise_key, uniform
        r = new_runs()[0]
        self.assertEqual(float(fast._draws([r])[0]), uniform(noise_key(r.pair, r.think, 0, 7), 0))
        with self.assertRaises(ValueError):
            make_engine("fast", model, seed=1.5)

    def test_forward_read_spread_model_one_sequence_per_forward(self):
        """A model placed on several devices (accelerate's hf_device_map) is read one sequence per forward, whatever the
        budget, with the same activations as the batched read; a single-device model keeps the batched read."""
        model = tiny_qwen3()
        seqs = [prompt(1, 9), prompt(2, 14), prompt(3, 5)]
        positions = [[8, 2], [13, 0], [4, 1]]
        batched = make_engine("reference", model)
        self.assertEqual((batched.spread, batched.read_batch_max), (False, None))
        sizes, forward = [], batched._forward
        with mock.patch.object(batched, "_forward", side_effect=lambda **kw: sizes.append(kw["input_ids"].shape[0]) or forward(**kw)):
            acts, lo = batched.forward_read(seqs, positions)
        self.assertEqual(sizes, [3])                                               # one batch (unlimited CPU budget)
        model.hf_device_map = {"model.embed_tokens": 0, "model.layers.0": 0, "model.layers.1": 1, "lm_head": 1}
        try:
            spread = make_engine("reference", model)
            self.assertEqual((spread.spread, spread.read_batch_max), (True, 1))
            sizes, forward = [], spread._forward
            with mock.patch.object(spread, "_forward", side_effect=lambda **kw: sizes.append(kw["input_ids"].shape[0]) or forward(**kw)):
                acts1, lo1 = spread.forward_read(seqs, positions)
        finally:
            del model.hf_device_map
        self.assertEqual(sizes, [1, 1, 1])                                         # one sequence per forward
        np.testing.assert_allclose(acts1.astype(np.float32), acts.astype(np.float32), rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(lo1, lo, rtol=1e-3, atol=1e-3)
        self.assertFalse(make_engine("fast", model).spread)                       # one device: not spread

    def test_forward_read_logodds_at(self):
        """The tool-call log-odds come from logodds_at whatever the order of the positions (decision listed second)."""
        model = tiny_qwen3()
        seqs = [prompt(1, 9), prompt(2, 14)]
        for kind in ("reference", "fast"):
            engine = make_engine(kind, model)
            acts1, lo1 = engine.forward_read(seqs, [[8, 2], [13, 5]])                       # decision first
            acts2, lo2 = engine.forward_read(seqs, [[2, 8], [5, 13]], logodds_at=[8, 13])   # evidence first
            self.assertTrue((acts1[:, ::-1] == acts2).all())
            self.assertEqual(lo1.tolist(), lo2.tolist())
            _, lo3 = engine.forward_read(seqs, [[2, 8], [5, 13]])                           # default: first position
            self.assertNotEqual(lo3.tolist(), lo1.tolist())
            for bad in ([8], [8, 14], [-1, 13]):
                with self.assertRaises(ValueError):
                    engine.forward_read(seqs, [[2, 8], [5, 13]], logodds_at=bad)

    def test_forward_read(self):
        """forward_read: activations at the read layers' outputs and the tool-token log-odds at the first position."""
        model = tiny_qwen3()
        engine = make_engine("fast", model)
        seqs = [prompt(1, 9), prompt(2, 14), prompt(3, 5)]
        positions = [[8, 2, 4], [13, 0, 7], [4, 1, 3]]
        acts, lo = engine.forward_read(seqs, positions)
        self.assertEqual(acts.shape, (3, 3, 2, 64))
        self.assertEqual(str(acts.dtype), "float16")
        for j, (s, pos) in enumerate(zip(seqs, positions)):
            with torch.no_grad():
                out = model(input_ids=torch.tensor([s]), output_hidden_states=True)
            h = out.hidden_states[1][0, pos]                    # output of decoder layer 0 (read layer 0.5)
            got = torch.tensor(acts[j, :, 0]).double()
            self.assertTrue(torch.allclose(got, h, rtol=2e-3, atol=2e-3))
            lg = out.logits[0, pos[0]].float()
            want = lg[TOOL] - torch.logsumexp(torch.cat([lg[:TOOL], lg[TOOL + 1:]]), 0)
            self.assertAlmostEqual(float(lo[j]), float(want), places=4)
        ref = make_engine("reference", model)
        acts2, lo2 = ref.forward_read(seqs, positions)
        self.assertTrue((acts == acts2).all())


class _Rows:
    """A recording function with rollback (as grs.engine.parity.RefRecorder): (turn, index, log-probs) per run key."""

    def __init__(self):
        self.rows = {}

    def __call__(self, run, lp):
        self.rows.setdefault(run.key, []).append((len(run.turns), len(run.partial), lp.detach().clone()))

    def rollback(self, run, n):
        rows = self.rows.get(run.key, [])
        while rows and rows[-1][0] == len(run.turns) and rows[-1][1] >= n:
            rows.pop()


class _RecorderFloatOom:
    """A recording function that starts with lp.float(), as the parity recorders do. Its first call for a batch row
    other than the first (a decode step whose earlier rows are already recorded) gets an out-of-memory error from
    lp.float(). rollback() goes to the wrapped recorder."""

    def __init__(self, inner, engine):
        self.inner, self.engine, self.fired, self.before = inner, engine, [], None

    def __call__(self, run, lp):
        live = self.engine._live
        if not self.fired and any(r is run for r in live[1:]):
            from grs.engine.hf_reference import OOM
            self.fired.append(run.key)
            self.before = {k: len(v) for k, v in self.inner.rows.items()}   # rows when the OOM hits
            with mock.patch.object(torch.Tensor, "float", side_effect=OOM("simulated OOM in the recorder")):
                lp.float()
        lp.float()
        self.inner(run, lp)

    def rollback(self, run, n):
        self.inner.rollback(run, n)


def flaky(engine, kind, after):
    """Make the engine raise one out-of-memory error in a batched decode step (the after-th): the reference engine in
    the decode forward (its chunk is rolled back); the fast engine after sampling, before the token is committed."""
    from grs.engine.hf_reference import OOM
    state = dict(n=0, oom=0)
    if kind == "reference":
        real = engine._forward

        def forward(**kw):
            x = kw["input_ids"]
            if x.shape[0] > 1 and x.shape[1] == 1:
                state["n"] += 1
                if state["n"] == after:
                    state["oom"] += 1
                    raise OOM("simulated")
            return real(**kw)
        engine._forward = forward
    else:
        real = engine._pick

        def pick(logits, rows, u):
            out = real(logits, rows, u)
            if len(rows) > 1:
                state["n"] += 1
                if state["n"] == after:
                    state["oom"] += 1
                    raise OOM("simulated")
            return out
        engine._pick = pick
    engine.flaky = state
    return engine


@unittest.skipIf(torch is None, "torch / transformers not installed")
class RecorderOomTest(unittest.TestCase):
    """Recorded log-probs belong to committed tokens only: an OOM retry leaves no stale or duplicate row."""

    def recorded(self, kind, after=None):
        engine = make_engine(kind, tiny_qwen3())
        rec = _Rows()
        engine.record = rec
        if after is not None:
            flaky(engine, kind, after)
        out = drive(engine, new_runs())
        return engine, rec, out

    def test_rows_once_per_committed_token(self):
        for kind in ("reference", "fast"):
            with self.subTest(engine=kind):
                _, clean, want = self.recorded(kind)
                engine, rec, got = self.recorded(kind, after=3)
                self.assertEqual(engine.flaky["oom"], 1)
                self.assertEqual(got, want)
                for key, toks in got.items():
                    idx = [(t, i) for t, i, _ in rec.rows[key]]
                    self.assertEqual(idx, [(t, i) for t, turn in enumerate(toks) for i in range(len(turn))], key)
                    for (_, _, a), (_, _, b) in zip(rec.rows[key], clean.rows[key]):
                        self.assertLess(float((a - b).abs().max()), TOL)

    def test_trace_rows_once_per_committed_token(self):
        # record=True (trace): the fast engine's trace no longer gains a row for a step that is retried
        fast = make_engine("fast", tiny_qwen3())
        flaky(fast, "fast", 3)
        out = drive(fast, new_runs())
        self.assertEqual(fast.flaky["oom"], 1)
        for key, toks in out.items():
            self.assertEqual(len(fast.trace[key]), sum(map(len, toks)), key)

    def test_oom_in_the_recorder_rolls_back_the_step(self):
        # the OOM comes from the recording function's lp.float() on the second row of a batched decode step: the rows
        # this step recorded are removed with the uncommitted step, the recovery runs, and the retried step records
        # each row once (no row half-committed)
        _, clean, want = self.recorded("fast")
        engine = make_engine("fast", tiny_qwen3())
        rec = _RecorderFloatOom(_Rows(), engine)
        engine.record = rec
        with mock.patch.object(engine, "_recover", wraps=engine._recover) as recover:
            got = drive(engine, new_runs())
        self.assertEqual(len(rec.fired), 1)
        self.assertGreater(sum(rec.before.values()), 0)
        recover.assert_called()
        self.assertEqual(engine.stats["ooms"], 1)
        self.assertEqual(got, want)
        for key, toks in got.items():
            idx = [(t, i) for t, i, _ in rec.inner.rows[key]]
            self.assertEqual(idx, [(t, i) for t, turn in enumerate(toks) for i in range(len(turn))], key)
            for (_, _, a), (_, _, b) in zip(rec.inner.rows[key], clean.rows[key]):
                self.assertLess(float((a - b).abs().max()), TOL)

    def test_trace_oom_in_the_recorder(self):
        # record=True keeps a trace: a failed _rec_rows removes this step's trace rows too
        from grs.engine.hf_reference import OOM
        fast = make_engine("fast", tiny_qwen3())
        real, fired = fast._rec, []

        def rec(r, lp):                                         # the first non-first row of a batched step fails
            if not fired and any(x is r for x in fast._live[1:]):
                fired.append(r.key)
                raise OOM("simulated")
            return real(r, lp)
        fast._rec = rec
        out = drive(fast, new_runs())
        self.assertEqual((len(fired), fast.stats["ooms"]), (1, 1))
        for key, toks in out.items():
            self.assertEqual(len(fast.trace[key]), sum(map(len, toks)), key)

    def test_plain_recorder_gets_each_row_once(self):
        # a plain recording function (no rollback) with an OOM injected on the second row of a batched step: the engine
        # wraps the function (CommitRecorder), the failed step's buffered rows are dropped with it, and each committed
        # row reaches the function once, with len(run.partial) = its index
        from grs.engine.hf_reference import OOM, CommitRecorder
        for kind in ("reference", "fast"):
            with self.subTest(engine=kind):
                _, clean, want = self.recorded(kind)
                engine = make_engine(kind, tiny_qwen3())
                rows = {}

                def plain(run, lp):
                    rows.setdefault(run.key, []).append((len(run.turns), len(run.partial), lp.detach().clone()))
                engine.record = plain
                self.assertIsInstance(engine.record, CommitRecorder)
                self.assertIs(engine.record.f, plain)
                state, fired = {}, []
                real_rec, real_chunk = engine._rec, getattr(engine, "gen_chunk", None)

                def gen_chunk(batch, waiting=0):            # reference: remember the chunk's batch
                    state["batch"] = batch
                    return real_chunk(batch, waiting)

                def rec(r, lp):                             # the second row of a batched step or chunk: OOM
                    batch = engine._live if kind == "fast" else state.get("batch", [])
                    if not fired and any(x is r for x in batch[1:]):
                        fired.append((r.key, len(r.partial), sum(map(len, rows.values()))))
                        raise OOM("simulated OOM on the second row")
                    return real_rec(r, lp)
                engine._rec = rec
                if kind == "reference":
                    engine.gen_chunk = gen_chunk
                got = drive(engine, new_runs())
                self.assertEqual(len(fired), 1)
                if kind == "fast":
                    self.assertEqual(engine.stats["ooms"], 1)   # the normal recovery ran, then the step was retried
                self.assertEqual(got, want)
                for key, toks in got.items():
                    idx = [(t, i) for t, i, _ in rows[key]]
                    self.assertEqual(idx, [(t, i) for t, turn in enumerate(toks) for i in range(len(turn))], key)
                    for (_, _, a), (_, _, b) in zip(rows[key], clean.rows[key]):
                        self.assertLess(float((a - b).abs().max()), TOL)
                self.assertEqual(engine.record.rows, {})        # nothing left buffered

    def test_recorders_with_rollback_are_not_wrapped(self):
        from grs.engine.hf_reference import CommitRecorder
        from grs.engine.parity import RefRecorder
        engine = make_engine("fast", tiny_qwen3())
        for value in (True, False, _Rows(), RefRecorder()):
            engine.record = value
            self.assertIs(engine.record, value)
        wrapped = CommitRecorder(lambda run, lp: None)
        engine.record = wrapped
        self.assertIs(engine.record, wrapped)                   # never wrapped twice

    def run_standalone(self, ooms, comparer=None, made=None):
        """grs.engine.parity.main --tiny with engines that hit one OOM in a batched decode (or none); comparer
        replaces grs.engine.parity.FastComparer."""
        from grs.engine import get_engine as real_get_engine
        from grs.engine import parity
        made = [] if made is None else made

        def get_engine(kind):
            engine = real_get_engine(kind)
            made.append((kind, engine))
            if ooms:
                flaky(engine, kind, 3)
            return engine
        out = io.StringIO()
        with mock.patch.object(parity, "get_engine", get_engine), contextlib.redirect_stdout(out), \
                mock.patch.object(parity, "FastComparer", comparer or parity.FastComparer):
            code = parity.main(["--tiny", "--attention", "sdpa", "--turn1", "24", "--turn2", "12"])
        return code, made, out.getvalue()

    def test_standalone_parity_survives_an_oom_in_the_fast_recorder(self):
        # the real comparer, with an OOM in its lp.float() on a non-first row of a batched decode step
        from grs.engine import parity
        from grs.engine.hf_reference import OOM
        made, fired = [], []

        class FlakyComparer(parity.FastComparer):
            def __call__(self, run, lp):
                live = dict(made)["fast"]._live
                if not fired and any(r is run for r in live[1:]):
                    fired.append(run.key)
                    with mock.patch.object(torch.Tensor, "float", side_effect=OOM("simulated OOM in the recorder")):
                        return super().__call__(run, lp)
                return super().__call__(run, lp)
        code, made, text = self.run_standalone(ooms=False, comparer=FlakyComparer, made=made)
        self.assertEqual(code, 0, text)
        self.assertIn("PARITY PASS", text)
        self.assertEqual(len(fired), 1)
        self.assertEqual(dict(made)["fast"].stats["ooms"], 1)

    def test_standalone_parity_survives_oom_retries(self):
        code, made, text = self.run_standalone(ooms=True)
        self.assertEqual(code, 0, text)
        self.assertIn("PARITY PASS", text)
        self.assertEqual([(k, e.flaky["oom"]) for k, e in made], [("reference", 1), ("fast", 1)])

    def test_standalone_parity_keeps_the_mixed_batch(self):
        # none, d+4 and rand1+4 (each from the prompt and from inside turn 1) decode in one batch in both engines
        from grs.engine.hf_reference import ReferenceEngine
        sizes, real = [], ReferenceEngine.gen_chunk

        def gen_chunk(self, batch, waiting=0):
            sizes.append(len(batch))
            return real(self, batch, waiting)
        with mock.patch.object(ReferenceEngine, "gen_chunk", gen_chunk):
            code, made, text = self.run_standalone(ooms=False)
        self.assertEqual(code, 0, text)
        self.assertEqual(max(sizes), 6)
        self.assertEqual(dict(made)["fast"].stats["max_batch"], 6)
        self.assertIn("mixed batch: up to 6 of 6 runs (conditions none, d+4, rand1+4)", text)


@unittest.skipIf(torch is None, "torch / transformers not installed")
class LoadTest(unittest.TestCase):
    """load() resolves one commit sha and loads the tokenizer and the weights at it."""

    SHA = "b968826d9c46dd6066d109eabc6255188de91218"

    def test_resolve_commit(self):
        from grs.engine import hf_reference as hr
        with mock.patch("transformers.AutoConfig.from_pretrained", side_effect=AssertionError("no network")):
            self.assertEqual(hr.resolve_commit("Qwen/Qwen3-8B", self.SHA), self.SHA)        # a full sha: no lookup
        other = "a" * 40
        with mock.patch("transformers.AutoConfig.from_pretrained",
                        return_value=types.SimpleNamespace(_commit_hash=other)) as conf:
            self.assertEqual(hr.resolve_commit("Qwen/Qwen3-8B", None), other)              # main's commit now
            self.assertEqual(hr.resolve_commit("Qwen/Qwen3-8B", "main"), other)
        conf.assert_called_with("Qwen/Qwen3-8B", revision="main")
        with mock.patch("transformers.AutoConfig.from_pretrained", side_effect=ValueError("needs remote code")), \
                mock.patch("huggingface_hub.model_info", return_value=types.SimpleNamespace(sha=other)) as info:
            self.assertEqual(hr.resolve_commit("x/remote-code", "v1"), other)
        info.assert_called_once_with("x/remote-code", revision="v1")
        with tempfile.TemporaryDirectory() as local:
            self.assertIsNone(hr.resolve_commit(local, None))                             # a local folder: no commit
        with mock.patch("transformers.AutoConfig.from_pretrained", return_value=types.SimpleNamespace()), \
                mock.patch("huggingface_hub.model_info", return_value=types.SimpleNamespace(sha=None)):
            with self.assertRaisesRegex(RuntimeError, "commit sha"):
                hr.resolve_commit("x/y", None)

    def load(self, revision, resolved, loaded, engine_name="reference"):
        from grs.config import RunConfig
        from grs.engine import get_engine
        from grs.engine import hf_reference as hr
        cfg = RunConfig(model="Qwen/Qwen3-8B", revision=revision, dataset="realenv_v6", stages=[], prompt_conds=[],
                        branch_conds=[], prompt_reps={"off": 1, "on": 1}, branch_reps=1, branch_kinds=[], out_dir="-",
                        source_dir=None, seed=3)
        model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=loaded))
        engine = get_engine(engine_name)
        with mock.patch.object(hr, "resolve_commit", return_value=resolved) as res, \
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value="tok") as tok, \
                mock.patch.object(hr, "load_model", return_value=model) as load, \
                mock.patch.object(hr.Engine, "setup") as setup:
            engine.load(cfg)
        res.assert_called_once_with("Qwen/Qwen3-8B", revision)
        tok.assert_called_once_with("Qwen/Qwen3-8B", revision=resolved)
        self.assertEqual(load.call_args.args[:2], ("Qwen/Qwen3-8B", resolved))
        self.assertEqual(setup.call_args.kwargs["seed"], 3)
        self.load_kwargs = load.call_args.kwargs
        return engine

    def test_load_device_map(self):
        """More than one GPU: the reference engine loads with device_map balanced (the weights split evenly); the fast
        engine, one GPU and the CPU keep the single-device behaviour."""
        from grs.engine import hf_reference as hr
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual((hr.load_device(True), hr.load_device(False)), ("cpu", "cpu"))
            self.load(None, self.SHA, self.SHA)
            self.assertEqual(self.load_kwargs["device"], "cpu")
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch("torch.cuda.device_count", return_value=1):
            self.assertEqual((hr.load_device(True), hr.load_device(False)), ("cuda", "cuda"))
            self.load(None, self.SHA, self.SHA)
            self.assertEqual(self.load_kwargs["device"], "cuda")
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch("torch.cuda.device_count", return_value=2):
            self.assertEqual((hr.load_device(True), hr.load_device(False)), ("balanced", "cuda"))
            self.load(None, self.SHA, self.SHA)
            self.assertEqual(self.load_kwargs["device"], "balanced")                # reference: split evenly over the GPUs
            self.load(None, self.SHA, self.SHA, engine_name="fast")
            self.assertEqual(self.load_kwargs["device"], "cuda")                    # fast: one GPU (KV buffers)

    def test_load_at_one_sha(self):
        engine = self.load(None, self.SHA, self.SHA)                   # revision null: main's commit, both from it
        self.assertEqual(engine.revision_resolved, self.SHA)
        with self.assertRaisesRegex(RuntimeError, "loaded config is from"):
            self.load(None, self.SHA, "c" * 40)


@unittest.skipIf(torch is None, "torch / transformers not installed")
class HybridTest(unittest.TestCase):
    """Linear-attention hybrids: the engines let the model build its cache, never left-pad, run each turn at B=1."""

    def continuation_diff(self, model):
        """Max logit difference between a cache continued over a multi-token chunk and one forward."""
        base, head = model.get_decoder(), model.get_output_embeddings()
        x = torch.tensor([prompt(7, 20)])
        with torch.no_grad():
            full = head(base(input_ids=x).last_hidden_state[:, -1])
            cache = base(input_ids=x[:, :12], use_cache=True).past_key_values
            multi = head(base(input_ids=x[:, 12:], past_key_values=cache, use_cache=True).last_hidden_state[:, -1])
        return float((full - multi).abs().max())

    def check(self, kind):
        with quiet_fallback_notices():
            return self._check(kind)

    def _check(self, kind):
        model = tiny_hybrid(kind)
        diff = self.continuation_diff(model)
        ok = diff < 1e-4
        ref, fast = make_engine("reference", model), make_engine("fast", model)
        self.assertTrue(fast.hybrid)
        self.assertEqual(fast.hybrid_reuse, ok, f"{kind}: continuation diff {diff:.3g}")
        caps = {k: [5, 4, 3] for k in "abcd"}
        a = drive(ref, new_runs(), caps=caps)
        b = drive(fast, new_runs(), caps=caps)
        self.assertEqual(compare_traces(self, ref, fast, "abcd", tol=HYBRID_TOL), [])
        self.assertEqual(a, b)
        self.assertEqual(fast.stats["max_batch"], 1)
        seqs, positions = [prompt(1, 9), prompt(2, 14)], [[8, 2], [13, 5]]
        acts, _ = fast.forward_read(seqs, positions)              # right-padded batch: causal, so pads come after
        alone, _ = fast.forward_read(seqs[:1], positions[:1])
        self.assertLess(float(abs(acts[:1].astype("float32") - alone.astype("float32")).max()), 1e-2)
        return ok, diff

    @unittest.skipUnless(has_model_type("qwen3_5"), "transformers has no qwen3_5 model type")
    def test_qwen3_5_hybrid(self):
        ok, diff = self.check("qwen3_5")
        self.assertTrue(ok, f"Qwen3.5 cache should continue over a multi-token chunk (diff {diff:.3g})")

    @unittest.skipUnless(has_model_type("qwen3_next"), "transformers has no qwen3_next model type")
    def test_qwen3_next_hybrid(self):
        self.check("qwen3_next")                                  # 4.57.1: no multi-token continuation -> re-read


if __name__ == "__main__":
    unittest.main()
