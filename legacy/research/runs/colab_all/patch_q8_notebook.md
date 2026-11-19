# q8_pending.ipynb: edits after build_q8_notebook.py (7 Nov 2026)
The built notebook was edited in place (user: "Just edit it. I'm fine with you editing it."); the data cell is unchanged.
A copy from before the edit is not kept in the repo (scratchpad only).
- Cell 5 (new): the tools cell (`paste_progress_gen.py`): TOKEN_BUDGET 300k, progress prints, `step_turn` / `save_state` / `run_live`.
- Cell 6 (QA, replaced): the 2x2 build (unchanged, skipped when `qa_did.npz` is on Drive), then the dose sweep
  (x0.25/0.5/1 of the direction's size vs same-size random, must_none, weak_none) as one live batch, saved after every
  turn to `qa_state.json` and resumed from it. The old 4x pushes are gone.
- Cell 7 (QF): the checkpointed version (`paste_qf_checkpointed.py`), gated by `RUN_QF` (default False: old setting).
- Cell 9 (QS): gated by `RUN_QS` (default False: old setting).
- Cell 3: `RUN_QF, RUN_QS = False, False`. Intro table updated. The rescue cell and an empty cell were removed.
