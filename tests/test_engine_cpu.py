"""Generation engines on tiny random models, CPU, float64 (skips without torch).

The reference engine is the v6 port (colab_v6_runner.py gen_chunk, sample_rows, pick_batch); the fast engine keeps each
run's KV cache across turns and batch changes. In float64 both give the same log-probs to ~1e-15, so greedy tokens must
agree; a position whose top-1 margin is below MARGIN is not compared (recorded instead), as numerics could flip it.
"""

import copy
import importlib.util
import unittest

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
    model = cls(cfg).eval()
    return model.float() if kind == "qwen3_next" else model.double()


def make_engine(kind, model, slots=None, greedy=True):
    from grs.engine import get_engine
    engine = get_engine(kind)
    engine.setup(model, end_ids={END, EOT}, end_map={EOT: END}, pad_id=PAD, tool_ids=[TOOL], sampling=SAMPLING,
                 read_layers=[0.5, 1.0], steer_layer=0.5, slots=slots, greedy=greedy, record=True)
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
    """Per generated token: log-probs within tol; greedy tokens equal unless the reference margin is below MARGIN."""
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
class EngineTest(unittest.TestCase):
    def pair(self, model=None, slots=None):
        model = model if model is not None else tiny_qwen3()
        return make_engine("reference", model), make_engine("fast", model, slots=slots)

    def test_fast_matches_reference_tiny(self):
        ref, fast = self.pair()
        a = drive(ref, new_runs())
        b = drive(fast, new_runs())
        skipped = compare_traces(self, ref, fast, "abcd")
        if not skipped:
            self.assertEqual(a, b)
        self.assertEqual(fast.stats["max_batch"], 4)

    def test_fast_matches_reference_sliding_window(self):
        ref, fast = self.pair(tiny_olmo3_sliding())
        a = drive(ref, new_runs())
        b = drive(fast, new_runs())
        if not compare_traces(self, ref, fast, "abcd"):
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
            drive(fast, runs)
        finally:
            handle.remove()
        want_prefill = sum(prompts[k] + sum(1 + len(s) for s in SUFFIX[k][:2]) for k in prompts)
        self.assertEqual(fast.stats["prefill_tokens"], want_prefill)
        # every token but each run's last suffix (never stepped) was read exactly once, decode included
        total_read = sum(len(r.ids) - len(SUFFIX[r.key][2]) - 1 for r in runs)
        self.assertEqual(sum(seen), total_read)
        self.assertEqual(fast.stats["prefill_tokens"] + fast.stats["decode_tokens"], total_read)

    def test_oom_shrinks_batch(self):
        """An OOM on the first batched decode rolls the step back, shrinks the slots, and the tokens stay the same."""
        fast = make_engine("fast", tiny_qwen3(), slots=3)
        want = drive(make_engine("fast", tiny_qwen3(), slots=3), new_runs())
        real, calls = fast._forward, {"oom": 0}

        def flaky(**kw):
            if kw["input_ids"].shape[0] > 1 and calls["oom"] == 0:
                calls["oom"] += 1
                from grs.engine.hf_reference import OOM
                raise OOM("simulated")
            return real(**kw)

        fast._forward = flaky
        got = drive(fast, new_runs())
        self.assertEqual(calls["oom"], 1)
        self.assertEqual(fast.stats["ooms"], 1)
        self.assertLess(fast.slots, 3)
        self.assertLess(fast.stats["max_batch_after_oom"], 3)
        self.assertEqual(got, want)

    def test_same_tokens_alone_and_in_mixed_batch(self):
        """Keyed sampling: a run draws the same tokens alone, in a mixed batch, and with fewer slots."""
        model = tiny_qwen3()
        alone = make_engine("fast", model, greedy=False)
        mixed = make_engine("fast", model, greedy=False)
        narrow = make_engine("fast", model, greedy=False, slots=1)
        caps = {k: [12, 12, 12] for k in "abcd"}
        runs = new_runs("on")
        a = drive(alone, [runs[1]], caps=caps)["b"]
        b = drive(mixed, new_runs("on"), caps=caps)["b"]
        c = drive(narrow, new_runs("on"), caps=caps)["b"]
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        self.assertEqual(mixed.stats["max_batch"], 4)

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
        """waiting > 0: step returns at the first ended turn; rows that stay keep their cache (no re-read)."""
        model = tiny_qwen3()
        fast = make_engine("fast", model)
        runs = new_runs()
        for r in runs:
            r.turn_cap = CAPS[r.key][0]
        ended = fast.step(runs, waiting=1)
        self.assertEqual([r.key for r in ended], ["a"])           # cap 5 ends first
        rest = [r for r in runs if r not in ended]
        while rest:
            for r in fast.step(rest, waiting=1):
                rest.remove(r)
        read = fast.stats["prefill_tokens"] + fast.stats["decode_tokens"]
        self.assertEqual(read, sum(len(r.ids) + len(r.partial) - 1 for r in runs))   # each token read once
        ref = make_engine("reference", model)
        want = new_runs()
        for r in want:
            r.turn_cap = CAPS[r.key][0]
        ref.step(want)
        self.assertEqual([r.partial for r in runs], [r.partial for r in want])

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

    def continuation_ok(self, model):
        """True when a cache plus a multi-token chunk gives the one-shot result (the model keeps its state)."""
        base, head = model.get_decoder(), model.get_output_embeddings()
        x = torch.tensor([prompt(7, 20)])
        with torch.no_grad():
            full = head(base(input_ids=x).last_hidden_state[:, -1])
            cache = base(input_ids=x[:, :12], use_cache=True).past_key_values
            multi = head(base(input_ids=x[:, 12:], past_key_values=cache, use_cache=True).last_hidden_state[:, -1])
        diff = float((full - multi).abs().max())
        print(f"\n[{type(model).__name__}, transformers {transformers.__version__}] multi-token continuation max "
              f"logit diff {diff:.3g}")
        return diff < 1e-4

    def check(self, kind):
        model = tiny_hybrid(kind)
        ok = self.continuation_ok(model)
        ref, fast = make_engine("reference", model), make_engine("fast", model)
        self.assertTrue(fast.hybrid)
        self.assertEqual(fast.hybrid_reuse, ok)
        caps = {k: [5, 4, 3] for k in "abcd"}
        a = drive(ref, new_runs(), caps=caps)
        b = drive(fast, new_runs(), caps=caps)
        if not compare_traces(self, ref, fast, "abcd", tol=HYBRID_TOL):
            self.assertEqual(a, b)
        self.assertEqual(fast.stats["max_batch"], 1)
        seqs, positions = [prompt(1, 9), prompt(2, 14)], [[8, 2], [13, 5]]
        acts, _ = fast.forward_read(seqs, positions)              # right-padded batch: causal, so pads come after
        alone, _ = fast.forward_read(seqs[:1], positions[:1])
        self.assertLess(float(abs(acts[:1].astype("float32") - alone.astype("float32")).max()), 1e-2)
        return ok

    @unittest.skipUnless(has_model_type("qwen3_5"), "transformers has no qwen3_5 model type")
    def test_qwen3_5_hybrid(self):
        self.assertTrue(self.check("qwen3_5"), "Qwen3.5 cache should continue over a multi-token chunk")

    @unittest.skipUnless(has_model_type("qwen3_next"), "transformers has no qwen3_next model type")
    def test_qwen3_next_hybrid(self):
        self.check("qwen3_next")                                  # 4.57.1: no multi-token continuation -> re-read


if __name__ == "__main__":
    unittest.main()
