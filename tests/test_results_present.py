"""results/MANIFEST.md: the table is valid through the end of the file; every "in repo" file exists and is at most
50 MB; tracked files outside the table's "in repo" rows are not committed; no tracked file in results/ or
experiments/ is over 50 MB."""

import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "results/MANIFEST.md"
LIMIT = 50 * 1024 * 1024
WHERE = {"in repo", "duplicate", "local only (research machine)", "Drive-only pending", "not found"}
COLUMNS = ["path", "where", "size", "source", "sha256", "regenerate"]
HEADER = "| " + " | ".join(COLUMNS) + " |"


def cells(line):
    return [cell.strip() for cell in line.strip()[1:-1].split("|")]


def parse_manifest(text):
    """Rows of the manifest table as dicts. The table must run to the end of the file: every line after the
    separator is a well-formed row (no blank lines, no other text), and no table row appears before the header."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]  # the final newline
    starts = [i for i, line in enumerate(lines) if line == HEADER]
    if len(starts) != 1:
        raise ValueError(f"expected one table header {HEADER!r}, found {len(starts)}")
    start = starts[0]
    for i, line in enumerate(lines[:start]):
        if line.startswith("|"):
            raise ValueError(f"line {i + 1}: table row before the header")
    if start + 1 >= len(lines) or cells(lines[start + 1]) != ["---"] * len(COLUMNS):
        raise ValueError("missing or bad separator line")
    rows = []
    for i in range(start + 2, len(lines)):
        line = lines[i]
        if not (line.startswith("| ") and line.endswith(" |")):
            raise ValueError(f"line {i + 1}: not a table row (the table must run to the end of the file): {line!r}")
        values = [v.strip("`") for v in cells(line)]
        if len(values) != len(COLUMNS):
            raise ValueError(f"line {i + 1}: {len(values)} cells, expected {len(COLUMNS)}")
        row = dict(zip(COLUMNS, values))
        if not row["path"] or row["where"] not in WHERE:
            raise ValueError(f"line {i + 1}: bad path or where")
        if not row["size"].isdigit():
            raise ValueError(f"line {i + 1}: size is not a byte count")
        if row["sha256"] and not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"line {i + 1}: bad sha256")
        rows.append(row)
    if not rows:
        raise ValueError("no table rows")
    paths = [row["path"] for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate paths in the manifest")
    return rows


def tracked_files(test):
    """Tracked files (repo-relative strings); skips the test when git is not available."""
    if shutil.which("git") is None:
        test.skipTest("git not available")
    done = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True)
    if done.returncode != 0:
        test.skipTest("not a git checkout")
    return [p for p in done.stdout.decode().split("\0") if p]


class ManifestParseTest(unittest.TestCase):
    def test_manifest_parses_to_eof(self):
        rows = parse_manifest(MANIFEST.read_text())
        self.assertGreater(sum(row["where"] == "in repo" for row in rows), 0, "no 'in repo' rows parsed")

    def test_stray_blank_line_fails(self):
        lines = MANIFEST.read_text().split("\n")
        start = lines.index(HEADER)
        middle = start + 2 + (len(lines) - start - 2) // 2
        broken = "\n".join(lines[:middle] + [""] + lines[middle:])
        with self.assertRaises(ValueError):
            parse_manifest(broken)

    def test_malformed_row_fails(self):
        text = MANIFEST.read_text()
        with self.assertRaises(ValueError):
            parse_manifest(text + "| `x` | in repo | 1 |\n")
        with self.assertRaises(ValueError):
            parse_manifest(text + "some text after the table\n")
        with self.assertRaises(ValueError):
            parse_manifest(text.replace(HEADER, "| `x` | in repo | 1 | s |  |  |\n" + HEADER, 1))


class ResultsPresentTest(unittest.TestCase):
    def test_in_repo_files_exist(self):
        for row in parse_manifest(MANIFEST.read_text()):
            if row["where"] != "in repo":
                continue
            path = REPO_ROOT / row["path"]
            self.assertTrue(path.is_file(), row["path"])
            self.assertFalse(path.is_symlink(), row["path"])
            self.assertLessEqual(path.stat().st_size, LIMIT, row["path"])
            self.assertEqual(path.stat().st_size, int(row["size"]), row["path"])

    def test_local_only_rows_say_how_to_regenerate(self):
        for row in parse_manifest(MANIFEST.read_text()):
            if row["where"] == "local only (research machine)":
                self.assertTrue(row["regenerate"], row["path"])

    def test_not_in_repo_rows_are_not_tracked(self):
        tracked = set(tracked_files(self))
        for row in parse_manifest(MANIFEST.read_text()):
            if row["where"] not in ("in repo", "not found"):
                self.assertNotIn(row["path"], tracked, f"{row['path']} is listed as {row['where']}")

    def test_no_large_tracked_files(self):
        for name in tracked_files(self):
            if name.startswith(("results/", "experiments/")) and (REPO_ROOT / name).is_file():
                self.assertLessEqual((REPO_ROOT / name).stat().st_size, LIMIT, name)


if __name__ == "__main__":
    unittest.main()
