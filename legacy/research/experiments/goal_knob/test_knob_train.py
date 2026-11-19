"""Model-free checks. Run with the local MLX environment's Python + unittest."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("knob_train", Path(__file__).with_name("knob_train.py"))
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)


class KnobTests(unittest.TestCase):
    def test_teacher_alignment_and_padding(self):
        feed, active = k.teacher_input(9, [11, 12, 13])
        self.assertEqual(feed[:3], [9, 11, 12])
        self.assertEqual(active[:3], [0, 1, 1])
        self.assertEqual(len(feed), 16)
        self.assertEqual(active[3:], [0] * 13)

    def test_single_target_never_pushes_prompt(self):
        _, active = k.teacher_input(9, [11])
        self.assertFalse(any(active))
        with self.assertRaises(ValueError):
            k.teacher_input(9, [])

    def test_explicit_mask_overrides_single_token_shape(self):
        add = k.Injection(lambda x, **kw: x)
        add.vector = np.ones(3)
        x = np.zeros((1, 1, 3), dtype=np.float32)
        np.testing.assert_array_equal(add(x), x)
        add.active = np.zeros((1, 1, 1))
        np.testing.assert_array_equal(add(x), x)
        add.active = np.ones((1, 1, 1))
        np.testing.assert_array_equal(add(x), np.ones_like(x))

    def test_loss_sign_rewards_antisymmetric_response(self):
        # Synthetic logp: S(+v)=-a, S(-v)=a, so J=a and loss=-a.
        def loss(a, even_disturbance):
            total = 0
            for _ in ("strong_start", "weak_start"):
                for target_sign in (1, -1):
                    for steering_sign in (-1, 1):
                        lp = -target_sign * steering_sign * a / 2 + even_disturbance
                        total += k.objective_weight(target_sign, steering_sign, 1) * lp
            return total
        self.assertAlmostEqual(loss(2, 0), -2)
        self.assertAlmostEqual(loss(2, 100), -2)
        self.assertLess(loss(2, 0), loss(1, 0))

    def test_labels_keep_damage_separate(self):
        self.assertEqual(k.turn_label("still thinking", 10, 10), "cut")
        self.assertEqual(k.turn_label("still thinking", 9, 10), "broken")
        self.assertEqual(k.turn_label("done </think> final", 9, 10), "stop")
        self.assertEqual(k.turn_label('</think><tool_call>{bad', 9, 10), "tool")
        self.assertEqual(k.turn_label('</think><function=bash>', 9, 10), "tool")

    def test_normalization_rejects_degenerate_vectors(self):
        with self.assertRaises(ValueError):
            k.unit(np.zeros(3))
        with self.assertRaises(ValueError):
            k.unit(np.array([np.nan]))
        self.assertAlmostEqual(float(np.linalg.norm(k.unit(np.array([3., 4.])))), 1)


if __name__ == "__main__":
    unittest.main()
