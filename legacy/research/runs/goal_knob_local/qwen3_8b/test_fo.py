"""Tests for fo_train.py on a tiny random MLX Qwen3 (float32): prefix-cache parity, push placement, gradient check.
Usage: ../../mlx_venv/bin/python test_fo.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fo_train as F  # noqa: E402


def tiny():
    import mlx.core as mx
    from mlx_lm.models import qwen3
    mx.random.seed(0)
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
                           num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=300, num_key_value_heads=2,
                           max_position_embeddings=4096, head_dim=16, tie_word_embeddings=False, rope_theta=10000.0)
    m = qwen3.Model(args)
    mx.eval(m.parameters())
    return m


class FO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tiny()
        rng = np.random.default_rng(0)
        cls.prefix = rng.integers(0, 300, 300).tolist()
        cls.keep = rng.integers(0, 300, 40).tolist()
        cls.stop = rng.integers(0, 300, 30).tolist()

    def test_prefix_cache_matches_full_forward(self):
        import mlx.core as mx
        kv = F.prefix_kv(self.m, self.prefix[:-1])
        got = F.logprobs(self.m, kv, self.prefix[-1], self.keep, 2, None)
        lg = self.m(mx.array([self.prefix + self.keep[:-1]]))[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        want = mx.take_along_axis(lp[len(self.prefix) - 1:], mx.array(self.keep)[:, None], axis=-1)[:, 0]
        np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-4)

    def test_push_only_on_fed_positions(self):
        """Pushing v on the fed positions == a full forward with v added at block L from the last prefix token on."""
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        L, v = 2, mx.array(np.random.default_rng(1).standard_normal(64).astype(np.float32))
        kv = F.prefix_kv(self.m, self.prefix[:-1])
        got = F.logprobs(self.m, kv, self.prefix[-1], self.keep, L, v)
        ids = self.prefix + self.keep[:-1]
        tm = self.m.model
        h = tm.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, None)
        sel = (mx.arange(len(ids)) >= len(self.prefix) - 1)[None, :, None]
        for i, layer in enumerate(tm.layers):
            h = layer(h, mask, None)
            if i == L - 1:
                h = h + mx.where(sel, v, 0.0)
        lg = self.m.lm_head(tm.norm(h))[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        want = mx.take_along_axis(lp[len(self.prefix) - 1:], mx.array(self.keep)[:, None], axis=-1)[:, 0]
        np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-4)

    def test_gradient_matches_finite_differences(self):
        import mlx.core as mx
        L = 2
        kv = F.prefix_kv(self.m, self.prefix[:-1])
        last = self.prefix[-1]
        base = {"keep": F.logprobs(self.m, kv, last, self.keep, L, None).mean(),
                "stop": F.logprobs(self.m, kv, last, self.stop, L, None).mean()}
        rng = np.random.default_rng(2)
        v = mx.array(rng.standard_normal(64).astype(np.float32))
        d = rng.standard_normal(64).astype(np.float32)
        d = mx.array(d / np.linalg.norm(d))
        for sign in (1, -1):
            f = lambda p: F.pair_loss(self.m, kv, last, self.keep, self.stop, base, L, p["v"], sign)
            (val, m), g = F._vg(f, {"v": v})
            eps = 1e-2
            fd = (float(f({"v": v + eps * d})[0]) - float(f({"v": v - eps * d})[0])) / (2 * eps)
            an = float((g["v"] * d).sum())
            self.assertLess(abs(fd - an), 1e-3 + 1e-2 * abs(fd), (sign, fd, an))

    def test_short_feed_refused(self):
        kv = F.prefix_kv(self.m, self.prefix[:-1])
        with self.assertRaises(AssertionError):
            F.logprobs(self.m, kv, self.prefix[-1], self.keep[:5], 2, None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
