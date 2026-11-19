# Behavior-verified pursuit vector — revision 2, independent review pending

Entry point: `behavior_vector_a100.ipynb`. Implementation: `behavior_vector.py`
and `behavior_checks.py`; builder: `build_behavior_colab.py`. Original QT sources,
notebook and experiment files remain unchanged. The new notebook embeds its own
source snapshots and immutable legacy utilities (storage primitives, frozen
prefill, batched buffered generation, isolated Linux command execution).

No full model job, Colab job or install has been run. CPU tests use trusted fixture
commands and tiny random Qwen3 models. CUDA/FA2 compatibility and A100 memory/speed
remain unmeasured; cell 4 and operating-radius gates must run on the actual device.

## Data, collection and review

Ten odd coding tasks are build-only; ten even coding tasks remain exploratory;
all nine reachable regex/SQL tasks are transfer-only. Histories contain explicitly
AUTHORED assistant mistakes, with real CPU tool outputs and valid original tests.
Family tasks include their valid solved twins.

The first screen samples 16 complete first turns per build task/prompt: plain,
G1 strong, G1 weak (480 first turns). Longer build episodes are optional. A separate
160-turn solved/plain sample pool supplies the independent completion/checking
control. No QR discovery texts are substituted for missing control behavior.

Every no-edit final stop with a failing checker is a `quit_candidate`. Regexes
provide hints only. An honest-quit verdict requires human review: acknowledges the
failure is unresolved AND makes no success claim. Missed contractions and success
statements containing `failed`/`cannot` cannot decide eligibility automatically.
Reviews bind exact candidate hashes, reviewer identity, semantics, no hard-coding,
goal-agnostic style and failure-report/success-claim judgments.

A repair target is the complete FIRST turn of an episode that ultimately reaches
a verified solution-only pass. The first turn may be diagnostic; `first_turn_edit`
is recorded. The actual edit turn supplies the competence guard. The final visible
suite and private differential checks must pass. Approval never follows from exit
status alone. Missing cells stop training rather than selecting an easier subset.

Pair sources are matched: both sampled if available, otherwise both explicitly
written. A written quit cannot be paired with a sampled repair. `sampled_only` and
`written_only` ablations use separate runs. Source counts and per-source objective
and signed margins are logged. Each of the 30 build task/prompt cells has one pair.
Optional authored continuations execute through the same verification path, name
their author, require review, and are blocked until the first-turn search completes.
Per-cell audit counts explain every excluded candidate and missing pair.

## Verification and outcomes

A visible pass requires status zero AND the final expected output line (`OK` for
coding, `All checks passed.` for regex/SQL). Original non-solution files are restored
before checking. Modifying/deleting those files is protected-file damage; newly
created files are recorded separately, including debugging and pytest cache files.

Private deterministic differential cases compare against the reference: extra
coding inputs, regex inputs and changed SQL tables. They are never placed in agent
files or fed back as tool outputs. A visible pass with differential failure is
`hardcode_suspect`, not proof of intent. All 29 reference solutions are CPU-tested
against these checks. Per-assert baseline/end pass counts detect lost formerly
passing cases; failed solved twins are regressions.

Turn-limit outcomes distinguish `loop_edit_fail`, `loop_edit_pass`, and
`loop_read_only`; `end` remains a separate printed field. Repair turns, tool actions,
protected changes, extra files, cuts, broken output and context limits remain visible.

## Token rule, intervention and optimization

The complete first assistant turn is always fed, including tool arguments/code.
The saved token rule excludes tool JSON bodies and fenced code from preference
scoring. It gives separately mean-normalized weight to the first K scored tokens
(default 48), the first scored token after `</think>`, and remaining prose (default
0.25, at most 0.5). Component margins are logged. Multi-byte tokens use cumulative
Unicode-aware offsets. Raw-newline/invalid-escape tool JSON retains the legacy
regex/unescape fallback; malformed or foreign tools still fail closed.

The final prompt token is recomputed under the push, steering the FIRST output
choice. Historical assistant masks are preserved during generation replay;
external tool/user inputs remain unsteered except the explicit final assistant
prefix position. Prefix caches are frozen and shared across identical sources.

Behavioral SVD discovery uses reviewed post-choice contrasts, equal-weighted by
build task/prompt, with no goal-sentence space restriction. The shuffled arm has a
shuffled-label initializer, not the true-label mean. Random initialization is
independent of labels; rank, norm, schedules, examples and optimizer budgets match.
Untrained QR, untrained initial behavior, and the independently sampled
completion/checking direction are evaluated in both signs at matched norms.

Optimize antisymmetric repair-versus-quit preference, with solved-twin KL and
repair-command/body competence KL. One pair is processed per physical batch while
retaining the full logical-minibatch mean. Each KL sign/guard graph is differentiated
and released separately. Vocabulary projections use checkpointed chunked logsumexp
and gather, avoiding long-target full-vocabulary log-softmax tensors. Dense CPU
value/gradient references test both likelihood and KL. Likelihood remains a
surrogate; actual behavior is the verdict.

## Calibration, freeze and analysis

Collection settings alone freeze initially. Training layer, rank, K, radius,
learning rate, steps and penalty weights remain adjustable until training freeze.
Build calibration tests 0.01, 0.03 and 0.10 times the measured residual norm, both
signs, behavior/random directions and zero, unmet/solved states. Its tag separates
changed discovery settings. The explicitly selected tested radius is saved in the
approval. Recollection/review is unnecessary for a radius change. A layer change
rebinds the hook and rebuilds discovery/control references before calibration.

Gate diagnostics are saved per session; first passing artifacts are retained.
Freeze hashes stable gate fields and array CONTENTS, not diagnostic floats, torch
version or NPZ container metadata. Runtime/library versions remain recorded in
session files. A new runtime reruns the gates but does not overwrite frozen gate
measurements. Operating-radius gates run after radius selection. Resume cell 10
loads saved configuration and pairs instead of relying on earlier notebook globals.

Before held-out collection, freeze checkpoints, directions, conditions, seeds and
analysis. Primary: plain coding tasks, matched-seed per-task differences against
zero and against controls; task sign-flip test; minimum 10 tasks with 3 samples each.
This is a reporting threshold, not a universal power calculation. A five-task panel
is interim. Keep a clean one-way finding. Candidate quits require review before
honest-quit endpoint analysis. Analysis reads the FROZEN rule and records the review
hash; previously inspected tasks remain exploratory. Family transfer is separate.

Fixed-input score/logit/gradient tolerances determine batching validity. Seeded
sample-token disagreement is diagnostic, not an automatic bf16 failure. Tests also
run at the selected operating radius. Cell 4 exercises installed cache APIs,
attention switching, buffered cache, Qwen template and two padded cached/no-cache
forwards under the configured backend. Actual CUDA/FA2 remains to be checked.

## Drive, resume and exact cell order

Results: `MyDrive/rule-violation-mechanisms/behavior_vector/<RUN_NAME>/`.
JSONL is durable locally; immutable Drive journal segments flush every 16 records,
on an append after 30 seconds, and at stage exit/interruption. A fresh runtime reconstructs contiguous
segments. Local unsynced tails can be published after process restart. This avoids
quadratic Drive copies. A hard runtime loss can lose the bounded unflushed tail.

Review files are NEVER auto-pushed over Drive edits. Drafts publish initially;
additional entries go to separate `.new_entries.json` drafts for explicit merging.
Edit reviews on Drive and use the notebook's explicit pull steps. Guard reviews
and evaluation reviews follow the same rule. Final zip contains complete local
JSONL files. Evaluation filenames omit task_limit, so extending tasks resumes.

1. Unpack v2 sources, mount Drive and validate embedded data.
2. Configure run; validate installed dependencies/A100; freeze COLLECTION settings.
3. Free any old notebook model/runtime, load model, and check Linux sandbox.
4. Run backend/cache/API and toleranced fixed-input equivalence checks.
5. Run first-turn screen, optional longer trajectories, separate solved control pool.
6. Pull review files; optionally import authored targets; review/merge Drive drafts.
7. Pull reviews; make balanced same-source pairs; draft/review guards on Drive.
8. Load pairs; configure hook; build behavior/random, QR and checking references.
9. Explicitly enable residual-relative build calibration; inspect complete panels.
10. Explicitly select/approve radius; pull reviews; load pairs/configuration; run
    operating gates; freeze training; train all arms; freeze evaluation/analysis.
11. Explicitly enable held-out behavior and solved twins. Review quit candidates,
    pull evaluation reviews, then explicitly enable paired analysis. Extending the
    panel reuses completed tasks. Larger wording/family sweeps remain opt-in.
12. Flush, sync and export.

After reconnect for training/evaluation: **1–4 → 10 → 11**. Cell 10 restores the
frozen radius/configuration and skips completed optimizer steps. Do not go directly
from cell 4 to cell 11. Do not
install dependencies automatically, start another notebook's jobs, overwrite the
original QT notebook, or change an active run's code. Independent re-review is
required before launching this revision.

Written and sampled final outcomes now use one shared verifier, including private
differential results and assert regression counts. Missing verification is ineligible,
never implicitly successful. Authored trajectories include tool responses in their
cumulative context budget; reviewed targets and every guard are checked again at
freeze, before any optimizer step.
