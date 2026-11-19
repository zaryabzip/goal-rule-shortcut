"""Layout checks: the October pipeline is kept in legacy/, the runtime dependencies are declared, grs imports."""

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class LayoutTest(unittest.TestCase):
    def test_legacy_kept(self):
        for relative_path in ("legacy/run.py", "legacy/probe.py", "legacy/domains/coding.py"):
            self.assertTrue((REPO_ROOT / relative_path).is_file(), relative_path)

    def test_runtime_dependencies(self):
        # transformers needs accelerate to load with device_map (the engines pass it)
        reqs = [l.split("#")[0].strip() for l in (REPO_ROOT / "requirements.txt").read_text().splitlines()]
        self.assertIn("accelerate==1.15.0", reqs)
        self.assertIn('"accelerate>=1.1.0",', (REPO_ROOT / "pyproject.toml").read_text())

    def test_package_imports(self):
        import grs

        self.assertEqual(grs.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
