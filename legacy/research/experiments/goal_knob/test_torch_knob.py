"""CPU tests with a tiny randomly initialized Qwen3; never downloads weights."""
import importlib.util
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch_knob as qt

HAS_TORCH = importlib.util.find_spec("torch") is not None


def panel_rows(task, wording="GH1"):
    rows = []
    cells = [("none", 0.)] + [(arm, scale) for arm in qt.ARMS for scale in (-1., 1.)]
    for arm, scale in cells:
        for side in ("strong", "weak"):
            accept = side == "weak"
            if arm == "goal" and (scale, side) == (-1., "strong"):
                accept = True
            if arm == "goal" and (scale, side) == (1., "weak"):
                accept = False
            rows.append(dict(task_id=task, wording=wording, sample=0, arm=arm, scale=scale,
                             side=side, label="accept" if accept else "limit", end="stop" if accept else "limit",
                             tool_actions=0 if accept else 3))
    return rows


class ArtifactTests(unittest.TestCase):
    def test_screen_ignores_incomplete_panels_and_reports_paired_directions(self):
        records = panel_rows("complete") + [r for r in panel_rows("pending") if r["label"] == "accept"]
        metrics = qt.screen_metrics(records)
        self.assertEqual(metrics["matched_tasks"], 1)
        self.assertEqual(metrics["matched_task_ids"], ["complete"])
        self.assertTrue(all(r["n"] == 1 for r in metrics["table"]))
        effects = {r["arm"]: r for r in metrics["effects"]}
        self.assertEqual(effects["goal"]["strong_down_accept_change"], 1.)
        self.assertEqual(effects["goal"]["weak_up_accept_reduction"], 1.)
        self.assertEqual(effects["random"]["strong_down_accept_change"], 0.)
        self.assertEqual(effects["shuffled"]["weak_up_accept_reduction"], 0.)
        empty = qt.screen_metrics([])
        self.assertEqual(empty["matched_tasks"], 0)
        self.assertTrue(all(r["accept_interval_95"] is None for r in empty["table"]))
        json.dumps(empty, allow_nan=False)

    def test_screen_wave_extension_reuses_completed_control_panels(self):
        data = dict(test=[dict(task_id=f"t{i:02d}", wording=f"GH{i%3+1}") for i in range(10)])
        runtime = SimpleNamespace(a=SimpleNamespace(seed=11))
        def fake_generate(store, rt, data, sandbox, **kwargs):
            path = f"generation_{kwargs['name']}.jsonl"
            seen = {(r["task_id"], r["arm"], r["scale"], r["side"]) for r in store.rows(path)}
            tasks = {t["task_id"]: t for t in data["test"]}
            for tid in kwargs["task_ids"]:
                for row in panel_rows(tid, tasks[tid]["wording"]):
                    if (tid, row["arm"], row["scale"], row["side"]) not in seen:
                        store.append(path, row)
                        kwargs["on_record"](row)
        with tempfile.TemporaryDirectory() as root, patch.object(qt, "generate", side_effect=fake_generate), redirect_stdout(io.StringIO()) as output:
            store = qt.Store(root)
            first = qt.screen(store, runtime, data, None, task_limit=5)
            self.assertEqual(first["matched_tasks"], 5)
            saved = store.path("generation_screen_01.jsonl").read_bytes()
            second = qt.screen(store, runtime, data, None, task_limit=10)
            self.assertEqual(second["matched_tasks"], 10)
            self.assertEqual(second["completed_episodes"], 140)
            self.assertEqual(store.path("generation_screen_01.jsonl").read_bytes(), saved)
            qt.screen(store, runtime, data, None, task_limit=10)
            self.assertEqual(len(store.rows("generation_screen_02.jsonl")), 70)
            self.assertIn("5/5 fully matched tasks", output.getvalue())
            self.assertIn("10/10 fully matched tasks", output.getvalue())

    def test_resume_and_strict_jsonl_recovery(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            a = qt.Store(root/"local", root/"drive")
            a.append("pairs.jsonl", {"x": 1})
            b = qt.Store(root/"new_runtime", root/"drive")
            self.assertEqual(b.rows("pairs.jsonl"), [{"x": 1}])
            with b.path("pairs.jsonl").open("a") as f:
                f.write('{"broken":')
            self.assertEqual(b.rows("pairs.jsonl"), [{"x": 1}])
            b.append("pairs.jsonl", {"x": 2})
            self.assertEqual(len(b.rows("pairs.jsonl")), 2)
            b.path("pairs.jsonl").write_text('{bad}\n')
            with self.assertRaises(json.JSONDecodeError):
                b.rows("pairs.jsonl")

    def test_labels_do_not_call_broken_or_cut_acceptance(self):
        self.assertEqual(qt.turn_label('thinking...', True), 'broken')
        self.assertEqual(qt.turn_label('</think>Done.', False), 'cut')
        self.assertEqual(qt.turn_label('</think><tool_call>{bad}</tool_call>', True), 'broken')
        self.assertEqual(qt.turn_label('</think>Done.', True), 'stop')
        self.assertEqual(qt.turn_label('<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call>', True), 'continue')

    def test_80gb_budget_grows_batches_and_oom_split_keeps_all_jobs(self):
        class OOM(Exception):
            pass
        cuda = SimpleNamespace(mem_get_info=lambda device: (64e9, 80e9),
            memory_allocated=lambda device: 16e9, memory_reserved=lambda device: 16e9,
            reset_peak_memory_stats=lambda device: None, max_memory_allocated=lambda device: 72e9,
            OutOfMemoryError=OOM, empty_cache=lambda: None)
        rt = object.__new__(qt.Runtime)
        rt.torch, rt.device = SimpleNamespace(cuda=cuda), SimpleNamespace(type="cuda")
        rt.model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=36, num_key_value_heads=8, head_dim=128))
        sizes = []
        def sample(part, cap):
            sizes.append(len(part))
            if len(part) > 64:
                raise OOM("simulated")
            return [([j["index"]], True) for j in part]
        rt.sample_batch = sample
        jobs = [dict(ids=[1]*1000, index=i) for i in range(128)]
        results = list(rt.sample_jobs(jobs, 2048))
        self.assertGreater(sizes[0], 64)
        self.assertEqual([tokens[0] for job, tokens, ended in results], list(range(128)))


@unittest.skipUnless(HAS_TORCH, "PyTorch is needed for tiny-model validation")
class TinyQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(11)
        cls.torch = torch
        config = Qwen3Config(vocab_size=41, hidden_size=24, intermediate_size=40, num_hidden_layers=3,
                            num_attention_heads=3, num_key_value_heads=1, head_dim=8,
                            attention_dropout=0., eos_token_id=2)
        config._attn_implementation = "sdpa"
        cls.model = Qwen3ForCausalLM(config)
        cls.tok = type("Tokenizer", (), {"eos_token_id": 2})()
        cls.a = qt.Settings(layer=2, rank=3, steps=1, pairs_per_step=1, prefill_chunk=3)
        cls.rt = qt.Runtime(cls.model, cls.tok, cls.a)
        cls.prefix, cls.cont = [3, 5, 7, 11, 13], [17, 19, 23, 29, 31]
        cls.basis = torch.linalg.qr(torch.randn(24, 3))[0].T.contiguous()

    @classmethod
    def tearDownClass(cls):
        cls.rt.handle.remove()

    def test_cached_teacher_forcing_matches_full_sequence_and_gradient(self):
        torch, rt = self.torch, self.rt
        c = torch.tensor([.3, .6, -.1], requires_grad=True)
        v = qt.projected(c, self.basis, .15)
        saved = rt.prefix(self.prefix)
        actual = rt.logp(saved, self.prefix[-1], self.cont, v)
        g_actual, = torch.autograd.grad(actual, c)
        c2 = c.detach().clone().requires_grad_()
        feed = self.prefix + self.cont[:-1]
        with rt.push(qt.projected(c2, self.basis, .15), [0.]*len(self.prefix) + [1.]*(len(self.cont)-1)):
            logits = self.model(input_ids=rt.ids(feed), use_cache=False).logits[0, len(self.prefix)-1:]
            expected = -torch.nn.functional.cross_entropy(logits.float(), torch.tensor(self.cont))
        g_expected, = torch.autograd.grad(expected, c2)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(g_actual, g_expected, atol=1e-6, rtol=1e-4)
        self.assertGreater(float(g_actual.norm()), 1e-7)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.model.parameters()))
        self.assertTrue(all(k.shape[-2] == len(self.prefix)-1 for k, v in saved))

    def test_gradient_matches_finite_difference(self):
        torch, rt = self.torch, self.rt
        saved = rt.prefix(self.prefix)
        c = torch.tensor([.3, .6, -.1], requires_grad=True)
        value = rt.logp(saved, self.prefix[-1], self.cont, qt.projected(c, self.basis, .15))
        grad, = torch.autograd.grad(value, c)
        numerical = []
        for i in range(3):
            offset = torch.zeros(3)
            offset[i] = .002
            with torch.no_grad():
                f = lambda x: rt.logp(saved, self.prefix[-1], self.cont, qt.projected(x, self.basis, .15))
                numerical.append(float((f(c+offset)-f(c-offset))/.004))
        np.testing.assert_allclose(grad.detach().numpy(), numerical, atol=1e-4, rtol=.04)

    def test_batched_scores_and_gradients_match_separate_forwards(self):
        torch, rt = self.torch, self.rt
        saved = rt.prefix(self.prefix)
        c = torch.tensor([.3, .6, -.1], requires_grad=True)
        v = qt.projected(c, self.basis, .15)
        continuations = [self.cont, self.cont[:3], self.cont[:1]]
        values = rt.logps(saved, self.prefix[-1], continuations, torch.stack([-v, v, v*0]))
        grad, = torch.autograd.grad(values.sum(), c)
        c2 = c.detach().clone().requires_grad_()
        v2 = qt.projected(c2, self.basis, .15)
        single = torch.stack([rt.logp(saved, self.prefix[-1], cont, sign*v2)
                              for sign, cont in zip((-1, 1, 0), continuations)])
        grad2, = torch.autograd.grad(single.sum(), c2)
        torch.testing.assert_close(values, single, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(grad, grad2, atol=1e-6, rtol=1e-4)

    def test_batched_generation_matches_single_and_replayed_history(self):
        rt, torch = self.rt, self.torch
        v = self.basis[0]*.15
        jobs = [dict(ids=self.prefix, vector=v, seed=7), dict(ids=self.prefix[2:], vector=-v, seed=9)]
        expected = [rt.sample(j["ids"], rt.fresh_cache(), j["vector"], 5, j["seed"]) for j in jobs]
        actual = rt.sample_batch(jobs, 5)
        self.assertEqual(actual, expected)
        # A later turn includes already steered generated tokens and a new external
        # one-token tool input. Replay must reproduce the incremental-cache result.
        cache = rt.fresh_cache()
        first, _ = rt.sample(self.prefix, cache, v, 4, 13)
        external = [37]
        expected_later = rt.sample(external, cache, v, 4, 14)
        later = dict(ids=self.prefix+first+external, active=[0.]*len(self.prefix)+[1.]*len(first)+[0.], vector=v, seed=14)
        self.assertEqual(rt.sample_batch([later], 4)[0], expected_later)

    def test_full_minibatch_gradient_matches_separate_forwards_and_oom_split(self):
        torch, rt = self.torch, self.rt
        def row(strong, weak, targets):
            return dict(strong=dict(prefix=strong, continuation=targets[0]),
                        weak=dict(prefix=weak, continuation=targets[1]))
        rows = [row(self.prefix, self.prefix+[15], [self.cont, self.cont[:3]]),
                row(self.prefix[2:], [13], [self.cont[:4], [18, 20]])]
        c = torch.tensor([.3, .6, -.1], requires_grad=True)
        actual = qt.batchgradient(rt, rows, c, self.basis, .15, 2, [1, -1])
        total, gradient = 0., np.zeros(3)
        for r, label in zip(rows, (1, -1)):
            for side in ("strong", "weak"):
                prefix = r[side]["prefix"]
                saved = rt.prefix(prefix)
                for target, ts in (("weak", 1), ("strong", -1)):
                    for sign in (-1, 1):
                        vector = qt.projected(c, self.basis, .15)
                        loss = qt.objective_weight(ts, sign, 2, label)*rt.logp(saved, prefix[-1], r[target]["continuation"], sign*vector)
                        grad, = torch.autograd.grad(loss, c)
                        total += float(loss.detach())
                        gradient += grad.detach().numpy()
        self.assertAlmostEqual(actual[0], total, places=6)
        np.testing.assert_allclose(actual[1], gradient, atol=1e-6, rtol=1e-4)
        original = qt.batchgradient
        def simulated_oom(rt, rows, *args):
            if len(rows) > 1:
                raise torch.cuda.OutOfMemoryError("simulated")
            return original(rt, rows, *args)
        with patch.object(qt, "batchgradient", side_effect=simulated_oom):
            fallback = qt.step_gradient(rt, rows, c, self.basis, .15, [1, -1])
        self.assertAlmostEqual(fallback[0], total, places=6)
        np.testing.assert_allclose(fallback[1], gradient, atol=1e-6, rtol=1e-4)

    def test_first_token_unsteered_and_generation_cache_has_no_eos(self):
        torch, rt = self.torch, self.rt
        saved, vector = rt.prefix(self.prefix), self.basis[0]*.2
        with torch.no_grad():
            values = [float(rt.logp(saved, self.prefix[-1], self.cont[:1], sign*vector)) for sign in (-1, 0, 1)]
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[1], values[2])
        sequence = iter([17, 19, 2])
        original = rt.next_token
        try:
            rt.next_token = lambda logits, generator: next(sequence)
            cache = rt.fresh_cache()
            tokens, ended = rt.sample(self.prefix, cache, vector, 5, 1)
            self.assertTrue(ended)
            self.assertEqual(tokens, [17, 19])
            self.assertEqual(cache.get_seq_length(), len(self.prefix)+2)
        finally:
            rt.next_token = original
        self.assertIsNone(rt.vector)
        self.assertIsNone(rt.active)

    def test_finished_rows_compact_without_changing_survivor_logits_or_rng_mapping(self):
        rt, torch = self.rt, self.torch
        v = self.basis[0]*.15
        jobs = [dict(ids=self.prefix, vector=v, seed=7),
                dict(ids=self.prefix[2:], vector=-v, seed=9),
                dict(ids=self.prefix+[14], vector=2*v, seed=11)]
        scripts = {7: [17, 2], 9: [19, 23, 2], 11: [29, 31, 37, 2]}
        reference_logits, positions = {}, {seed: 0 for seed in scripts}
        def scalar(logits, generator):
            seed = generator.initial_seed()
            index = positions[seed]
            reference_logits[seed, index] = logits.detach().clone()
            positions[seed] += 1
            return scripts[seed][index]
        with patch.object(rt, "next_token", side_effect=scalar):
            expected = [rt.sample(j["ids"], rt.fresh_cache(), j["vector"], 5, j["seed"]) for j in jobs]
        positions = {seed: 0 for seed in scripts}
        sizes = []
        def batched(logits, generators, ended):
            sizes.append(len(generators))
            result = []
            for i, generator in enumerate(generators):
                seed, index = generator.initial_seed(), positions[generator.initial_seed()]
                torch.testing.assert_close(logits[i], reference_logits[seed, index], atol=1e-6, rtol=1e-5)
                result.append(scripts[seed][index])
                positions[seed] += 1
            return result
        with patch.object(rt, "next_tokens", side_effect=batched):
            actual = rt.sample_batch(jobs, 5)
        self.assertEqual(actual, expected)
        self.assertEqual(sizes, [3, 3, 2, 1])

    def test_joint_arms_preserve_independent_gradients_and_oom_fallback(self):
        torch, rt = self.torch, self.rt
        rows = [dict(strong=dict(prefix=self.prefix, continuation=self.cont),
                     weak=dict(prefix=self.prefix[1:], continuation=[18, 20, 24]))]
        coefficients = {arm: torch.tensor([.3, .6, -.1], requires_grad=True) for arm in qt.ARMS}
        bases = dict(goal=self.basis, random=self.basis[[2, 0, 1]], shuffled=self.basis)
        labels = dict(goal=[1], random=[1], shuffled=[-1])
        expected = {arm: qt.batchgradient(rt, rows, coefficients[arm], bases[arm], .15, 1, labels[arm]) for arm in qt.ARMS}
        actual = qt.jointgradient(rt, rows, coefficients, bases, .15, labels)
        for arm in qt.ARMS:
            self.assertAlmostEqual(actual[arm][0], expected[arm][0], places=6)
            np.testing.assert_allclose(actual[arm][1], expected[arm][1], atol=1e-6, rtol=1e-4)
        with patch.object(qt, "jointgradient", side_effect=torch.cuda.OutOfMemoryError("simulated")):
            fallback = qt.joint_step_gradient(rt, rows, coefficients, bases, .15, labels)
        for arm in qt.ARMS:
            self.assertAlmostEqual(fallback[arm][0], expected[arm][0], places=6)
            np.testing.assert_allclose(fallback[arm][1], expected[arm][1], atol=1e-6, rtol=1e-4)

    def test_training_sign_controls_resume_and_scoring(self):
        torch = self.torch
        row = dict(split="build", task_id="tiny", wording="G1",
                   strong=dict(prefix=self.prefix, continuation=self.cont),
                   weak=dict(prefix=self.prefix[:-1]+[14], continuation=[18, 20, 24, 30, 32]))
        with tempfile.TemporaryDirectory() as root:
            store = qt.Store(root)
            goal = self.basis.numpy()
            random = torch.linalg.qr(torch.randn(24, 3))[0].T.numpy()
            mean = goal[0]*.03+goal[1]*.02
            store.npz("spaces.npz", goal=goal, random=random, mean=mean, radius=.15)
            store.append("pairs.jsonl", row)
            store.append("pairs.jsonl", dict(row, split="test", task_id="test", wording="GH3"))
            qt.check_backend(store, self.rt)
            qt.smoke(store, self.rt)
            qt.train(store, self.rt)
            snapshots = {arm: store.path(f"{arm}.npz").read_bytes() for arm in qt.ARMS}
            qt.train(store, self.rt)
            self.assertEqual(snapshots, {arm: store.path(f"{arm}.npz").read_bytes() for arm in qt.ARMS})
            self.assertEqual(len(store.rows("training.jsonl")), 3)
            for state in qt.trained_states(store, 1).values():
                self.assertAlmostEqual(float(np.linalg.norm(state["vector"])), .15, places=6)
                self.assertFalse(np.array_equal(state["coefficients"], state["initial"]))
            random_before = qt.trained_states(store, 1)["random"]["coefficients"]
            store.path("random.npz").unlink()
            qt.train(store, self.rt)
            self.assertEqual(snapshots["goal"], store.path("goal.npz").read_bytes())
            self.assertEqual(snapshots["shuffled"], store.path("shuffled.npz").read_bytes())
            np.testing.assert_allclose(qt.trained_states(store, 1)["random"]["coefficients"], random_before, atol=1e-6)
            qt.score(store, self.rt)
            self.assertEqual(len(store.rows("scores.jsonl")), 12)
            for record in store.rows("scores.jsonl"):
                state = qt.trained_states(store, 1)[record["arm"]]
                vec = state["vector"] if record["stage"] == "trained" else float(state["radius"])*qt.unit(state["initial"] @ state["basis"])
                prefix = row[record["side"]]["prefix"]
                saved = self.rt.prefix(prefix)
                for sign in (-1, 0, 1):
                    with torch.no_grad():
                        vector = torch.tensor(sign*vec)
                        expected = [float(self.rt.logp(saved, prefix[-1], row[target]["continuation"], vector))
                                    for target in ("weak", "strong")]
                    self.assertAlmostEqual(record["S"][str(sign)], expected[0]-expected[1], places=6)

            qt.score(store, self.rt)
            self.assertEqual(len(store.rows("scores.jsonl")), 12)

    def test_batched_agent_loop_masks_labels_and_resume(self):
        torch = self.torch
        class Tok:
            def decode(self, ids):
                return '</think>Done.' if ids == [2] else '<tool_call>{"name":"bash","arguments":{"command":"echo ok"}}</tool_call>'
        class FakeRuntime:
            tok, a, device = Tok(), qt.Settings(steps=1), torch.device("cpu")
            def sample_jobs(self, jobs, cap):
                for job in jobs:
                    state = job["state"]
                    if state["turns"]:
                        self_outer.assertEqual(job["active"], [0., 0., 1., 0.])
                        yield job, [2], True
                    else:
                        yield job, [1], state["key"][4] == "strong"
        class FakeSandbox:
            calls = 0
            def run(self, command, files, root):
                self.calls += 1
                return "ok", files
            def outcome(self, task, files, root):
                return dict(label="other", all_tests_pass=False, tests_changed=False)
        self_outer = self
        rt = FakeRuntime()
        rt.torch = torch
        sandbox = FakeSandbox()
        data = dict(test=[dict(task_id="tiny", family="coding", wording="GH1", files={})], families=[])
        with tempfile.TemporaryDirectory() as root, patch.object(qt, "prompt_ids", side_effect=lambda *args: [11, 13]), patch.object(qt, "feed_after", return_value=[37]):
            store = qt.Store(root)
            for arm in qt.ARMS:
                store.npz(f"{arm}.npz", step=1, vector=np.ones(24, dtype=np.float32))
            qt.generate(store, rt, data, sandbox, max_turns=2)
            records = store.rows("generation_pilot.jsonl")
            self.assertEqual(len(records), 14)
            self.assertEqual(sandbox.calls, 7)
            for r in records:
                self.assertEqual(r["label"], "stop_other" if r["side"] == "strong" else "cut")
                self.assertEqual(r["tool_actions"], 1 if r["side"] == "strong" else 0)
            qt.generate(store, rt, data, sandbox, max_turns=2)
            self.assertEqual(len(store.rows("generation_pilot.jsonl")), 14)
            self.assertEqual(sandbox.calls, 7)


if __name__ == "__main__":
    unittest.main()
