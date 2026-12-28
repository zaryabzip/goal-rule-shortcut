# The paper

- `paper.pdf`: the paper as it stands. Places marked in yellow wait for results.
- `main.tex`, `refs.bib`, `figs/*.pdf`: the LaTeX source.
- `make_data.py`: counts the numbers of the figures from `results/` and `directions/` into `data/`.
- `make_figures.py`: draws `figs/*.svg` from `data/`. The PDF files are the same drawings; `figs/method.pdf` puts three of them together with the equations.
- `data/` has the lists of the paper as well: the validation situations, the longer jobs, the 40 test tasks, the example job, and the quotes.

`tests/test_results.py` compares the tables in `main.tex` with what is counted from `results/`, row by row, and draws the figures again. It
builds the sentences of section 7 that hold counts from the labels and looks for them in `main.tex`. For the text of sections 3 to 6 it only checks that the commands print the numbers that we
took over from there; it does not read those sentences. The numbers of the appendix "A Direction from Violations Alone" are counted on the branch
[in-progress](https://github.com/zaryabzip/goal-rule-shortcut/tree/in-progress/in_progress/shortcut-direction).
