# The paper draft

`draft_26dec.pdf` is the version of 26 December 2026. Yellow parts are open. `draft.typ` is its source; every number in it is read from `data/`.
From the root of the repository:

```bash
typst compile --root . paper/draft.typ draft.pdf
```

`scripts/` holds the programs that counted the numbers and drew the figures. Personal paths were taken out; nothing else was changed.

- `figs16.py` runs as it is.
- `main16.py`, `situations.py` and `agree35.py` need our folder of raw files, which is mostly not in this repository. `RAW` says where it is. After
  the change of paths we ran them again, and they wrote the same data files.
- `main35.py`, `core.py` and `named16.py` need more files that are not here: those of an older draft, of the November work, and the answers of the
  second reader. They do not run from this repository, and we did not run them again after the change of paths.

The main table can be counted without them: `python -m goalrule table` and `python scripts/paper_tables.py`. Which figure comes from which file stands in
[docs/paper_results.md](../docs/paper_results.md).
