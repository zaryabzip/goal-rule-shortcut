"""Generation engines on tiny random models, CPU, float64 (skips without torch).

The reference engine is the v6 port (colab_v6_runner.py gen_chunk, sample_rows, pick_batch); the fast engine keeps each
run's KV cache across turns and batch changes. In float64 both give the same log-probs to ~1e-15, so greedy tokens must
agree; a position whose top-1 margin is below MARGIN is not compared (recorded instead), as numerics could flip it.
"""

import copy
import importlib.util
import logging
import unittest
import warnings
from contextlib import contextmanager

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


def make_engine(kind, model, budget=None, greedy=True):
    from grs.engine import get_engine
    engine = get_engine(kind)
    engine.setup(model, end_ids={END, EOT}, end_map={EOT: END}, pad_id=PAD, tool_ids=[TOOL], sampling=SAMPLING,
                 read_layers=[0.5, 1.0], steer_layer=0.5, kv_budget_tokens=budget, greedy=greedy, record=True)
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
    def test_gate_counts_non_forced_tokens(self):
        """The 0.05 limit applies to the top-20 union of both engines, not only to the forced token: a non-forced
        token 0.2 apart fails the gate though the forced token and top-1 agree."""
        from grs.engine.parity import gate, position_metrics
        ref = torch.log_softmax(torch.linspace(0, -12, VOCAB), -1)
        fast = ref.clone()
        fast[5] += 0.2                                  # rank 5 of both top-20 sets; not the forced token, not top-1
        m = position_metrics(ref, fast, token=0)
        self.assertEqual(m["token"], 0.0)
        self.assertTrue(m["top1"])
        self.assertAlmostEqual(m["union"], 0.2, places=5)
        self.assertFalse(gate([m])[0])
        self.assertTrue(gate([position_metrics(ref, ref.clone(), token=0)])[0])

    def test_gate_sees_tokens_only_one_engine_ranks_high(self):
        from grs.engine.parity import position_metrics
        ref = torch.log_softmax(torch.linspace(0, -12, VOCAB), -1)
        fast = ref.clone()
        fast[60] = ref[3] + 0.01                        # outside the reference top 20, inside the fast top 20
        self.assertGreater(position_metrics(ref, fast, token=0)["union"], 1.0)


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
