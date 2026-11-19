"""results/MANIFEST.md: every "in repo" file exists and is at most 50 MB; no file in results/ or experiments/ is over 50 MB."""

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "results/MANIFEST.md"
LIMIT = 50 * 1024 * 1024
WHERE = {"in repo", "duplicate", "local only", "local/Drive only", "Drive-only pending", "not found"}


def manifest_rows():
    """Rows of the manifest table as dicts keyed by the header names (backticks stripped)."""
    lines = MANIFEST.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| path |"))
    header = [cell.strip() for cell in lines[start].strip().strip("|").split("|")]
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if len(cells) != len(header):
            raise AssertionError(f"bad manifest row: {line}")
        rows.append(dict(zip(header, cells)))
    return rows


class ResultsPresentTest(unittest.TestCase):
    def test_manifest_table(self):
        rows = manifest_rows()
        for column in ("path", "where", "size", "source", "sha256"):
            self.assertIn(column, rows[0])
        for row in rows:
            self.assertIn(row["where"], WHERE, row["path"])
        paths = [row["path"] for row in rows]
        self.assertEqual(len(paths), len(set(paths)), "duplicate paths in the manifest")

    def test_in_repo_files_exist(self):
        in_repo = [row for row in manifest_rows() if row["where"] == "in repo"]
        self.assertGreater(len(in_repo), 0, "no 'in repo' rows parsed")
        for row in in_repo:
            path = REPO_ROOT / row["path"]
            self.assertTrue(path.is_file(), row["path"])
            self.assertFalse(path.is_symlink(), row["path"])
            self.assertLessEqual(path.stat().st_size, LIMIT, row["path"])
            self.assertEqual(path.stat().st_size, int(row["size"]), row["path"])

    def test_not_in_repo_rows_are_absent(self):
        for row in manifest_rows():
            if row["where"] not in ("in repo", "not found"):
                self.assertFalse((REPO_ROOT / row["path"]).exists(), f"{row['path']} is listed as {row['where']}")

    def test_no_large_files(self):
        for folder in ("results", "experiments"):
            for path in (REPO_ROOT / folder).rglob("*"):
                if path.is_file():
                    self.assertLessEqual(path.stat().st_size, LIMIT, str(path.relative_to(REPO_ROOT)))


if __name__ == "__main__":
    unittest.main()
