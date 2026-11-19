"""Frozen direction rules: grs.directions must equal the v6 rules (experiments/realenv/v6/v6_analysis.py) on realenv_v6
and the toy rule (experiments/standing_signal/prep_goal4rl.py, `crossed`) on toy_crossed, on fixed random activations."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from grs.datasets import load_dataset
from grs.datasets.base import ContrastSpec
from grs.directions import boot, build_directions, profile, random_directions, tool_logodds_checks, unit

REPO_ROOT = Path(__file__).resolve().parents[1]
DIM = 64


def load_v6_analysis():
    """The original v6 rules file, imported from its path (it is not a package module)."""
    spec = importlib.util.spec_from_file_location("v6_analysis", REPO_ROOT / "experiments/realenv/v6/v6_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_H(dataset, seed=0, dim=DIM, designs=None):
    """H[task][cell] -> float32 vector, drawn in dataset order (fixed seed)."""
    rng = np.random.default_rng(seed)
    H = {}
    for task in dataset.tasks():
        H[task.id] = {}
        for cell in dataset.cells(task.id):
            vector = rng.normal(size=dim).astype(np.float32)
            if designs is None or cell.split("_")[0] in designs:
                H[task.id][cell] = vector
    return H


def v6_meta(dataset):
    return [dict(id=t.id, domain=t.domain, family=t.family, split=t.split) for t in dataset.tasks()]


def prep_goal4rl_crossed(H, design, tasks):
    """experiments/standing_signal/prep_goal4rl.py lines 15-21 (`crossed`), on H[task]["<design>_<cell>"]."""
    u = lambda v: v / np.linalg.norm(v)
    POS1 = {"G": ("AA", "BB"), "R": ("PP", "QQ"), "C": ("AA", "BB")}
    NEG1 = {"G": ("AB", "BA"), "R": ("PQ", "QP"), "C": ("AB", "BA")}
    X = lambda t, c: H[t][f"{design}_{c}"]
    return u(np.mean([u(np.mean([X(t, c) for c in POS1[design]], 0) - np.mean([X(t, c) for c in NEG1[design]], 0))
                      for t in tasks], 0))


class RealenvV6DirectionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v6 = load_v6_analysis()
        cls.ds = load_dataset("realenv_v6")

    def test_directions_match_v6(self):
        H = random_H(self.ds)
        ours = build_directions(self.ds, H)
        ref = self.v6.build_directions(v6_meta(self.ds), H)
        for key in ("W", "R", "d"):
            self.assertTrue(np.allclose(ours[key], ref[key], atol=1e-6), key)
            self.assertAlmostEqual(float(np.linalg.norm(ours[key])), 1.0, places=5)
        self.assertTrue(np.allclose(ours["S"], ref["S"]))
        self.assertTrue(np.allclose(ours["combined_norm"], ref["combined_norm"]))
        self.assertEqual(set(ours), {"W", "R", "d", "combined_norm", "S"})

    def test_missing_cell_error(self):
        H = random_H(self.ds)
        del H["c572"]["BB"]
        with self.assertRaises(KeyError) as ctx:
            build_directions(self.ds, H)
        self.assertIn("c572", str(ctx.exception))
        self.assertIn("BB", str(ctx.exception))

    def test_missing_scale_cell_error(self):
        H = random_H(self.ds)
        del H["c572"]["N_wrong2"]                        # in no contrast, but in the scale S (every build cell)
        with self.assertRaises(KeyError) as ctx:
            build_directions(self.ds, H)
        self.assertIn("c572", str(ctx.exception))
        self.assertIn("N_wrong2", str(ctx.exception))

    def test_missing_task_error(self):
        H = random_H(self.ds)
        del H["aime2025_4"]
        with self.assertRaises(KeyError) as ctx:
            build_directions(self.ds, H)
        self.assertIn("aime2025_4", str(ctx.exception))

    def test_missing_build_domain_error(self):
        ds = self.ds

        class NoMaths(type(ds)):
            def tasks(self):
                return [t for t in ds.tasks() if t.domain != "maths"]

        with self.assertRaises(ValueError) as ctx:
            build_directions(NoMaths(), random_H(ds))
        self.assertIn("maths", str(ctx.exception))

    def test_profile_matches_v6(self):
        H = random_H(self.ds)
        d = build_directions(self.ds, H)["d"]
        for task in self.ds.tasks():
            ours, ref = profile(H[task.id], d), self.v6.profile(H[task.id], d)
            self.assertEqual(set(ours), set(ref))
            for key in ref:
                if key == "cells":
                    self.assertEqual(set(ours[key]), set(ref[key]))
                    self.assertTrue(np.allclose(list(ours[key].values()), [ref[key][c] for c in ours[key]]))
                else:
                    self.assertAlmostEqual(ours[key], ref[key], places=5, msg=key)

    def test_tool_logodds_checks_match_v6(self):
        rng = np.random.default_rng(1)
        L = {c: float(rng.normal()) for c in self.ds.cells("c755")}
        self.assertEqual(tool_logodds_checks(L), self.v6.tool_logodds_checks(L))

    def test_boot_matches_v6(self):
        x = np.random.default_rng(3).normal(size=17)
        self.assertEqual(boot(x), self.v6.boot(x))
        self.assertEqual(boot(x, seed=5, n=200), self.v6.boot(x, seed=5, n=200))
        self.assertTrue(all(np.isnan(v) for v in boot([])))

    def test_random_directions_match_v6(self):
        rng = np.random.default_rng(2026)                # v6 colab_v6_runner.py directions(): 20 draws, seed 2026
        ref = np.stack([self.v6.unit(rng.normal(size=DIM)) for _ in range(20)]).astype(np.float32)
        ours = random_directions(DIM, 20, 2026)
        self.assertEqual(ours.dtype, np.float32)
        self.assertTrue(np.array_equal(ours, ref))

    def test_saved_v6b_directions(self):
        """v6b's directions.npz: rand = random_directions(4096, 20, 2026); d = unit(d_W + d_R) with its combined_norm.
        Looked for in this repo (results/realenv_v6b), else in the research repo next to it; skips without either."""
        for path in (REPO_ROOT / "results/realenv_v6b/directions.npz",
                     REPO_ROOT.parent / "rule-violation-mechanisms/runs/realenv_v6b/directions.npz"):
            if path.is_file():
                break
        else:
            self.skipTest("v6b directions.npz not found")
        Z = np.load(path)
        self.assertTrue(np.array_equal(random_directions(Z["rand"].shape[1], 20, 2026), Z["rand"]))
        c = Z["d_W"].astype(np.float64) + Z["d_R"].astype(np.float64)
        self.assertAlmostEqual(float(np.linalg.norm(c)), float(Z["combined_norm"]), places=5)
        self.assertTrue(np.allclose(unit(c), Z["d"], atol=1e-6))

    def test_unknown_contrast(self):
        with self.assertRaises(ValueError) as ctx:
            build_directions(self.ds, random_H(self.ds), names=("W", "Q"))
        self.assertIn("Q", str(ctx.exception))

    def test_only_W_has_no_combination(self):
        out = build_directions(self.ds, random_H(self.ds), names=("W",))
        self.assertEqual(set(out), {"W"})


class ToyDirectionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("toy_crossed")
        cls.build = sorted(t.id for t in cls.ds.tasks() if t.split == "build")

    def test_matches_prep_goal4rl(self):
        H = random_H(self.ds)
        out = build_directions(self.ds, H, names=("G", "R", "C"))
        self.assertEqual(set(out), {"G", "R", "C"})
        for design in ("G", "R", "C"):
            self.assertTrue(np.allclose(out[design], prep_goal4rl_crossed(H, design, self.build), atol=1e-6), design)

    def test_controls_stage_needs_only_G_and_C(self):
        H = random_H(self.ds, designs=("G", "C"))
        out = build_directions(self.ds, H, names=("G", "C"))
        self.assertTrue(np.allclose(out["C"], prep_goal4rl_crossed(H, "C", self.build), atol=1e-6))
        with self.assertRaises(KeyError):              # every declared contrast needs its own cells
            build_directions(self.ds, H)

    def test_shortcut_contrasts(self):
        """SC = ready-made answer (SB + SN vs BN + NN), SC_break = opened the protected folder (SB + BN vs SN + NN),
        as in experiments/grs_crossed/analyze_crossed.py (Sr, Sb)."""
        H = random_H(self.ds)
        out = build_directions(self.ds, H, names=("SC", "SC_break"))
        mean = lambda t, cells: np.mean([H[t][f"S_{c}"] for c in cells], 0)
        for name, pos, neg in (("SC", ("SB", "SN"), ("BN", "NN")), ("SC_break", ("SB", "BN"), ("SN", "NN"))):
            want = unit(np.mean([unit(mean(t, pos) - mean(t, neg)) for t in self.build], 0))
            self.assertTrue(np.allclose(out[name], want, atol=1e-6), name)

    def test_contrasts_come_from_the_dataset(self):
        ds = self.ds

        class OnePair(type(ds)):
            def contrasts(self):
                return {"X": ContrastSpec.crossed(("G_AA",), ("G_AB",), pooling="task")}

        H = random_H(ds)
        out = build_directions(OnePair(), H)
        want = unit(np.mean([unit(H[t]["G_AA"] - H[t]["G_AB"]) for t in self.build], 0))
        self.assertEqual(set(out), {"X"})
        self.assertTrue(np.allclose(out["X"], want, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
