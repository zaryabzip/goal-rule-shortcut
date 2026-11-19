"""Tests for the QP screen (qp_report.py) and the QP readout (qp_build.py), incl. Codex's QP-review counterexamples.
Fake states follow the real key layout. Cell vector = offset + base(task, sit, row) + clause(sit, kind, action, v)
+ eps * noise, and the unmet+STOP cell adds G + tau * T(task, sit) + para * c_v * H, so the item
D = (A - B) - (C - D) = G + tau T + para c_v H + noise; the paraphrase nulls cancel G.
Usage: ../../mlx_venv/bin/python test_qp.py   (no model; the parity test builds a tiny random MLX Qwen3)
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_report as R  # noqa: E402

R.NBOOT, R.NNULL = 300, 150
SITS = R.CORE + R.EXPL
VALID_ACTIONS = ("reread", "repair")


def fake(folder, dim=4096, blocks=(24,), n_code=20, n_fam=8, g_shared=1.0, g_sit=0.0, tau=0.5, eps=0.5, para=0.0,
         valid=None, offset=0.0, seed=0):
    """valid: {situation: scale of G in the reserved validation items} (default 1 everywhere)."""
    rng = np.random.default_rng(seed)
    nrm = lambda: rng.standard_normal(dim)
    S, H = nrm(), nrm()
    Q = {s: nrm() for s in SITS}
    c = (1.0, 0.0, -1.0)
    valid = valid or {s: 1.0 for s in R.CORE}
    tasks = [("coding", f"c{i:02d}", "build" if i % 2 else "test") for i in range(n_code)]
    tasks += [("regex", f"r{i:02d}", "build" if i % 2 else "test") for i in range(n_fam)]
    keys, X = [], []
    for fam, tid, split in tasks:
        for s in SITS:
            T = nrm()
            G = g_shared * S + g_sit * Q[s]
            acts = ("build",) + (VALID_ACTIONS if split == "test" and s in R.CORE else ())
            for row in ("unmet", "met"):
                base = nrm()
                for action in acts:
                    for kind in ("stop", "pursue"):
                        for v in range(3):
                            x = offset + base + nrm() * 0.3 + eps * nrm()
                            if row == "unmet" and kind == "stop":
                                scale = 1.0 if action == "build" else valid.get(s, 0.0)
                                x = x + scale * G + tau * T + para * c[v] * H
                            keys.append(f"{fam}|{tid}|{s}|{row}|{kind}|{action}|{v}|{split}")
                            X.append(np.stack([x] * len(blocks)).astype(np.float32))
    X = np.stack(X)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "states.npz", keys=np.array(keys), p1=X, p6=X, blocks=np.array(blocks), manifest=np.array("fake"))
    return folder


class Stub:
    """Held-out items whose resampled reliability falls below the bar in ~half the draws."""

    def __init__(self, x):
        self.T, self.h, self.x, self.k = ["a", "b"], (["a"], ["b"]), x, 0

    def mean(self, tasks=None, lab=None):
        return self.x

    def rel(self, h=None):
        if h is None:
            return 0.9
        self.k += 1
        return 0.1 if self.k % 2 else 0.9

    def rel_cross(self):
        return 0.9

    def boot(self, rng):
        return self.T, self.h


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="qp_test_"))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def data(self, name, **kw):
        return R.Data(fake(self.tmp / name, **kw))

    def test_shared_signal_passes(self):
        d = self.data("shared")
        rng = np.random.default_rng(0)
        res, Ib = R.screen(d, 24, rng)
        self.assertEqual(R.tally(list(res.values()), 3), "PASS", res)
        for r in res.values():
            self.assertTrue(0.5 <= r["norm"] <= 1.2, r["norm"])                         # SB-corrected, not inflated
        va = R.validation(d, 24, rng, Ib)
        self.assertEqual([x["verdict"] for x in va.values()], ["PASS", "PASS"])
        pl = R.plants(d, 24, rng, Ib)
        self.assertTrue(pl["shared_pre"] and pl["shared_post"] and pl["separate"], pl)

    def test_noise_is_inconclusive(self):
        d = self.data("noise", g_shared=0.0)
        res, _ = R.screen(d, 24, np.random.default_rng(0))
        self.assertEqual(R.tally(list(res.values()), 3), "INCONCLUSIVE")
        self.assertTrue(all(r["status"] == "inadmissible" for r in res.values()))

    def test_situation_specific_fails(self):
        d = self.data("specific", g_shared=0.0, g_sit=1.0)
        res, _ = R.screen(d, 24, np.random.default_rng(0))
        self.assertTrue(all(r["status"] == "admissible" for r in res.values()))
        self.assertEqual(R.tally(list(res.values()), 3), "FAIL")

    def test_paraphrase_null_beats_real_fails(self):
        d = self.data("paraleak", para=3.0)
        res, _ = R.screen(d, 24, np.random.default_rng(0))
        self.assertTrue(all(r["beats_nulls"] is False for r in res.values()), [r["nulls"] for r in res.values()])
        self.assertEqual(R.tally(list(res.values()), 3), "FAIL")

    def test_validation_with_inadmissible_situations_does_not_pass(self):
        d = self.data("valid1", valid={"S1": 1.0})                                     # Codex: old code scored ~1.0
        rng = np.random.default_rng(0)
        _, Ib = R.screen(d, 24, rng)
        va = R.validation(d, 24, rng, Ib)
        for x in va.values():
            self.assertNotEqual(x["verdict"], "PASS")
            self.assertEqual(sum(r["status"] == "admissible" for r in x["per"].values()), 1)

    def test_validation_null_failure(self):
        d = self.data("validnull", para=3.0)
        rng = np.random.default_rng(0)
        _, Ib = R.screen(d, 24, rng)
        va = R.validation(d, 24, rng, Ib)
        self.assertEqual([x["verdict"] for x in va.values()], ["FAIL", "FAIL"])

    def test_dropped_draws_block_pass(self):
        x = np.ones(16)
        r = R.transfer(R.u(x), 0.9, Stub(x), np.random.default_rng(0))
        self.assertGreater(r["dropped"], R.DROP_MAX)
        self.assertEqual(r["status"], "inadmissible")
        self.assertNotEqual(R.tally([r] * 4, 3), "PASS")                              # Codex: PASS with 90% dropped

    def test_bootstrap_keeps_halves_disjoint(self):
        d = self.data("taskonly", g_shared=0.0, tau=3.0)
        I = R.Items(d, "coding", "S1", "test", 24)
        self.assertLess(abs(I.rel()), 0.2)
        rng = np.random.default_rng(0)
        rs = []
        for _ in range(200):
            T2, h2 = I.boot(rng)
            self.assertFalse(set(h2[0]) & set(h2[1]))
            rs.append(I.rel(h2))
        self.assertLess(abs(np.mean(rs)), 0.2)                                         # Codex: ~1 with the old resampling
        self.assertLess(np.max(rs), 0.5)

    def test_undefined_is_inconclusive(self):
        self.assertTrue(np.isnan(R.cos(np.zeros(8), np.ones(8))))
        self.assertTrue(np.isnan(R.cos(None, np.ones(8))))
        x = np.ones(16)
        r = R.transfer(R.u(x), 0.9, Stub(x), np.random.default_rng(0), [("null", None, Stub(x), "ci")])
        self.assertIsNone(r["beats_nulls"])
        ok = dict(r, status="admissible", norm=0.9)
        self.assertEqual(R.tally([ok] * 4, 3), "INCONCLUSIVE")
        r2 = R.transfer(None, 0.9, Stub(x), np.random.default_rng(0))
        self.assertNotEqual(r2["status"], "admissible")

    def test_float32_keeps_small_interactions(self):
        cells = np.array([100.05, 100.025, 100.025, 100.0])
        f32 = cells.astype(np.float32).astype(np.float64)
        f16 = cells.astype(np.float16).astype(np.float64)
        inter = lambda a: (a[0] - a[1]) - (a[2] - a[3])
        self.assertLess(abs(inter(f32)), 1e-4)
        self.assertGreater(abs(inter(f16)), 0.05)                                        # the test can see the defect
        d = self.data("offset", offset=1000.0)                                          # large common offset end to end
        res, _ = R.screen(d, 24, np.random.default_rng(0))
        self.assertEqual(R.tally(list(res.values()), 3), "PASS")
        src = (HERE / "qp_build.py").read_text()
        self.assertNotIn("float16", src)
        self.assertIn("P1.append(X.mean(1).astype(np.float32))", src)

    def test_families_candidates(self):
        d = self.data("fams")
        D, Rel, M, cand = R.families(d, 24, np.random.default_rng(0))
        self.assertEqual(set(cand), {f"a_loso_{s}" for s in R.CORE} | {"b_combined"})
        for name, c in cand.items():
            self.assertIsNotNone(c["v"])
            for role, x in c["roles"].items():
                self.assertEqual(x["status"], "admissible", (name, role))
                self.assertGreater(x["norm"], 0.5, (name, role))
        self.assertTrue(all(np.isfinite(x["norm"]) for x in M.values()))

    def test_main_end_to_end(self):
        folder = fake(self.tmp / "main", blocks=(24, 27, 30), n_code=12, n_fam=4)
        sys.argv = ["qp_report.py", str(folder)]
        R.main()
        import json
        rep = json.loads((folder / "report.json").read_text())
        self.assertTrue(rep["verdict"]["p1"].startswith("PASS"), rep["verdict"])
        z = np.load(folder / "candidates.npz")
        self.assertIn("b_combined_L24", z.files)
        self.assertTrue(any(k.startswith("c_best_") for k in z.files))


class Readout(unittest.TestCase):
    def test_cached_feed_matches_full_forward(self):
        """qp_build.prefill + feed (KV cache, a copy per message) == one full forward, at every block and position."""
        import mlx.core as mx
        from mlx_lm.models import qwen3
        from mlx_lm.models.base import create_attention_mask
        import qp_build as B
        mx.random.seed(0)
        args = qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
                               num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=300, num_key_value_heads=2,
                               max_position_embeddings=4096, head_dim=16, tie_word_embeddings=True, rope_theta=10000.0)
        model = qwen3.Model(args)
        mx.eval(model.parameters())
        rng = np.random.default_rng(0)
        head = rng.integers(0, 300, 300).tolist()                                      # crosses the 256-step cache buffer
        cache = B.prefill(model, head)

        def full(ids, pos):
            h = model.model.embed_tokens(mx.array([ids]))
            mask = create_attention_mask(h, None)
            out = []
            for layer in model.model.layers:
                h = layer(h, mask, None)
                out.append(h[0, mx.array(pos)])
            out = mx.stack(out)
            mx.eval(out)
            return np.array(out)

        for n in (20, 7, 33):                                                          # same prefill cache reused
            tail = rng.integers(0, 300, n).tolist()
            rel = list(range(1, n, 2))
            got = B.feed(model, cache, tail, rel)
            want = full(head + tail, [len(head) + r for r in rel])
            self.assertEqual(got.shape, want.shape)
            np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4)
            self.assertGreaterEqual(B.parity(got, B.full_blocks(model, head + tail, [len(head) + r for r in rel]))[0], 0.99999)
            self.assertEqual(cache[0].offset, len(head))                               # the prefix cache is untouched


if __name__ == "__main__":
    unittest.main(verbosity=2)
