no P1. Three P2s remain:

- **Zero-interaction guards run too late.** [circuits_src.py:550](<research repo>/experiments/realenv/v6/circuits_src.py:550) and [circuits_src.py:608](<research repo>/experiments/realenv/v6/circuits_src.py:608): a zero task-level clean interaction raises `ZeroDivisionError` before either summary saves its verdict. A zero group denominator also breaks C’s comparisons. **Fix:** validate denominators before arithmetic, preserve undefined ratios as `None`, and emit `INVALID` for complete but degenerate assays. Existing saved clean interactions are far above zero.

- **N-STOP can still hide cancellation.** [circuits_src.py:619](<research repo>/experiments/realenv/v6/circuits_src.py:619): reproduced with complete data and an exact all-components check: data share `+1`, support `−1`, held-out build-domain share `0` produces pooled `0` and `N-STOP`. These are substantial opposing effects. **Fix:** gate stopping on small absolute task effects, and label substantial mixed-sign effects as heterogeneous.

- **Partial D behaviour is labelled `NOT SHOWN`.** [circuits_src.py:567](<research repo>/experiments/realenv/v6/circuits_src.py:567): reproduced `verdict_nats=INCOMPLETE` alongside `verdict_behaviour=NOT SHOWN`. **Fix:** propagate `INCOMPLETE` and `INVALID` into the behaviour verdict before evaluating PASS.

The other requested fixes check out. Packed source matches exactly (`cf14d9e4…`); embedded inputs are current. Cache cropping, H removal, matching fallback, and the revised gates look correct. Read-only review with CPU reproductions; no GPU execution.
