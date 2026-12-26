# The paper draft

`draft_26dec.pdf` is the version of 26 December 2026. Yellow parts are open. `draft.typ` is its source; every number in it is read from `data/`.
From the root of the repository:

```bash
typst compile --root . paper/draft.typ draft.pdf
```

`scripts/` holds the programs that counted the numbers and drew the figures. `figs16.py` runs as it is. The others read raw files that are mostly not
in this repository: set `RAW` (and `OLD_REPO`, `SECOND_READER`) to the folders that hold them. Personal paths were taken out; nothing else was changed.
The main table can be counted without them: `python -m goalrule table` and `python scripts/paper_tables.py`. Which figure comes from which file stands in
[docs/paper_results.md](../docs/paper_results.md).
