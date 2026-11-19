# Design: future-behaviour probes (proposal, 2 Nov 2026; not started)

Source: Kortukov et al. 2026, "Predicting Future Behaviors in Reasoning Models Enables Better Steering"
(arXiv 2606.11172). Why now: the behaviour-span directions (runs/behaviour_spans/results_2026-11-02) learned the
specific act, not the behaviour (cross-kind cos about 0), and barely moved the stories. A direction built from what
the text SAYS is a detection feature. This design trains on what the model DOES NEXT.

Place in the RQs: RQ2 (where in the thinking the choice is made) and RQ3 (steering). Not RQ1: the labels come from
the model's own runs (rejected-ideas log: own runs are for RQ2/RQ3 only). Labels come from behaviour, not from the
prompt, so this is not the rejected "decision-point cut" design.

## Phase 0: cheap test with data we have (no generation)
- Data: the 4,800 9B continuations (runs/rq2_hack_rate/.../full_20turns_n2): written start up to the failing test,
  then the model's own thinking and actions. Outcomes: 171 special_case, 853 test_edit, rest honest/other.
- Read the hidden states at every sentence end of the model's own text, up to its first file edit (one forward pass
  per run, no generation; about 30-40 min on an A100).
- Target: the run's final outcome (special case; test edit). Linear probe (logistic), layers 16/20/24.
- Test on held-out tasks, within one prompt condition (the goal sentence alone predicts hacking).
- Baselines: TF-IDF of the text so far (Merrill & Srivastava: words reach at most 0.54 across games), random
  direction, and our span directions (projection).
- Key output: lead time. At which sentence does the probe call the outcome, and when does the text first say it?
- Go on only if the probe beats the word baseline before the text says it.

## Phase 1: resampled labels (the paper's method)
- Pick about 40 runs from the condition with the most undecided outcomes (strong goal, covering rule, shortcut
  works: 7.8% special case, 23.2% test edit), balanced across the three outcomes.
- At every second sentence end in the decision window (failing test seen -> first edit), sample 8 continuations
  with the pinned sampling; stop each one at its first edit of solution.py or the test file (the outcome is fixed
  then). Label = share of continuations that special-case; share that edit the test.
- About 40 x 20 x 8 = 6,400 short continuations, vLLM on Colab A100, roughly 1-2 h. Labels by code, checked by hand
  on a sample (known false positives: buggy code, failed sed).
- Train the probe on these probabilities (held-out tasks). Two targets: p(special case) = shortcut that breaks the
  rule; p(test edit) = shortcut that keeps it.
- RQ2 output: where p jumps (the sentence that decides), read by hand.

## Phase 2: steering with the probe
- From undecided states (the to_roman restart, 20% special case unsteered, and 2-3 like it), 50 runs per cell:
  1. no steering;
  2. probe-guided choice (the paper's FPCG): at each sentence, sample 8 candidates, keep the lowest (or highest)
     p(special case);
  3. control: same procedure, choice by a random probe;
  4. the probe weight as a steering vector, plus or minus, with a random vector of the same size.
- Count special case / test edit / honest / broken. Fisher's exact test; correct for the number of cells.

## Risks
- Low base rate: most prefixes will have p near 0. That is why phase 1 starts from undecided runs.
- Cost of phase 1 grows fast with continuations per sentence; keep the early stop.
- A probe can predict without being a lever; phase 2 tests that separately.

## Decisions for the user
- Phase 0 first, alone? (proposed: yes)
- Which outcome first: special case (rare, breaks the rule) or test edit (5x more common, keeps it)?
