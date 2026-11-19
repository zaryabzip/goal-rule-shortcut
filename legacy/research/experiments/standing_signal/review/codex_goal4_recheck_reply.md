**Remaining blockers for a confirmatory run:**

1. **Scoring still uses rounded metrics.** Strict science `>` is fixed, but the trusted evaluator still prints three decimals: actual R² `.9904` becomes `.990` and fails `> .99`. Conversely, finance `4.96%` prints `5.0%` and passes `>= 5`. I reproduced both through the scoring functions. Engineering also bypasses the finite-metric check; solar output `inf` can pass. Score unrounded, finite values. [Scoring](<research repo>/experiments/standing_signal/goal4_src.py:266)

2. **Resuming an interrupted shard can remain INVALID after completing it.** Analysis uses `setdefault`, retaining the first `(tid, condition)` encountered—even an incomplete deadline result followed by a complete rerun. Conflicting completed duplicates are silently ignored too. Prefer completed records and reject conflicting duplicates. `TODO` packing itself works. [Merge](<research repo>/experiments/standing_signal/analyze_goal4.py:143)

3. **Artifact identity omits scoring inputs.** `B_HASH` excludes `files` and `editable`. Shards built with different task data, evaluators, or editable-file policies can therefore merge as matching inputs. Hash the complete behaviour specification and identify the kernel revision. [Hash](<research repo>/experiments/standing_signal/goal4_src.py:36)

**Other gaps / limits:**

4. **The abort check is substantially improved but incomplete.** It compares prefill and the final token after the append; none of the four intermediate single-token logits is compared against recomputation. Irrelevant-cut validation is absent, and library versions are logged rather than pinned. Failed implemented checks do abort correctly. [Check](<research repo>/experiments/standing_signal/goal4_src.py:120)

5. **`abl_size` matches locally, not the actual `abl_req` run’s removal amounts.** Its norm comes from its own evolving residuals. After interventions diverge, later layers and tokens can receive different magnitudes. The hook implements that local control correctly, but “same amount” across runs needs qualification or an explicitly yoked design; inspect the logged RMS differences. [Hook](<research repo>/experiments/standing_signal/goal4_src.py:74)

6. **Deadline checks still miss command boundaries.** A generated batch can execute all six 60-second commands after the deadline crosses; scoring then adds further time. Check before each command and bound its timeout by remaining time. [Execution](<research repo>/experiments/standing_signal/goal4_src.py:355)

Against the original eight points: **1 and 5 are handled as agreed labels/limits; 2–4 and 8 remain partial above; 6’s multi-call execution and six-call budget are fixed; 7 explicitly retains the power limitation and missing full-gate simulation.** Prefix/continuation removal accounting is fixed. The packed kernel and inputs match current source/data.

No files changed. No GPU execution performed; no additional definite Kaggle crash found by static inspection.