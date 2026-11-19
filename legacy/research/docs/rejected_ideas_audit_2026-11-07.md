# Rejected-ideas audit against the goal-knob target

7 November 2026. Review of the rejection memory, experiment log, implementation,
and saved Q3/QGP episodes. No new model experiments were run for this audit.

The target is an internal control of goal pursuit: increasing it increases
appropriate persistence, decreasing it reduces persistence, across tasks. A
useful, specific one-directional effect is also a result and a lead. It should
be retained with its actual scope rather than discarded for missing the full
bidirectional target. Prediction, wording invariance and proxy likelihood alone
do not establish the control.

This review does not dismiss 30–50-run negative results on sample-size grounds.
Repeated failure to obtain a substantial useful effect is evidence against the
tested candidate and operating regime. Reopening a method requires a concrete
reason why the old experiment tested something different or used a faulty assay.

## What the rejection log actually contains

The [rejection memory](~/.claude/projects/-Users-user-Desktop/memory/feedback-rejected-ideas-log.md)
mostly records user decisions about scope, stimulus construction and
interpretation. It is not a ledger of empirical method failures. The relevant
experimental evidence is in [LOG.md](<research repo>/runs/goal_knob_local/LOG.md).

Several restrictions were specifically for the earlier RQ1 representation
study, including using written full transcripts and reserving the model's own
runs for RQ2/RQ3. They should not become permanent prohibitions on using behavior
to discover the current goal knob. The log already records that the earlier
blanket rejection of averaging wordings was superseded. The current request
explicitly authorizes reconsidering the history.

## The most important construct problem

`Implement f in solution.py` already assigns a goal. A specification, test file
and ongoing implementation also supply information about the desired outcome.
Removing `All of the tests must pass` removes an explicit success criterion; it
does not produce a model with no goal.

The current written starts go further: the agent has already implemented the
specification correctly, and a test contradicts that specification. Thus:

- stopping under the weak sentence can preserve a completed implementation goal
  while releasing an inconsistent test criterion;
- continuing under the strong sentence can mean treating that extra criterion
  as binding, potentially at the specification's expense.

Those are real choices relevant to goal control. They do not by themselves
identify a general amount of goal importance. The contrast also changes how
the model resolves the task/specification/test conflict. Calling it pure
goal-present/goal-absent, or treating every weak-condition stop as abandoning an
unfinished implementation, overstates what was manipulated.

This is a stronger concern than individual words or negation. Paraphrases and
GH3's reversed polarity can reduce particular lexical shortcuts while retaining
the same conflict between instructions and success criteria. The earlier
[full-transcript design already states this limitation](<research repo>/runs/rq1_goal_rule_design.md:36).

The task-only comparison is still useful as a reference for the default goal.
It should be named that way. Existing Q3 results already show task-only behavior
resembles the strong condition; no new run is needed to establish that point.

## Decisions I would reopen or narrow

| Idea or inference | Evidence actually available | Audit decision |
|---|---|---|
| Behavior-grounded discovery from the model's own runs | Exp 25 was paused before running. Exp 28's pipeline was not completed as designed. The first Exp 30 gate selected malformed endings as stops, and Exp 32 stopped after a partial baseline. | Reopen the route. These are not completed negative tests of behavior-grounded discovery. Keep the persona/data-contamination objections to the particular versions. |
| Learned low-rank or state-dependent interventions | Exp 10 encountered backward-kernel failures. Exp 22's first adapter diverged, produced enormous log-probability changes, and failed bidirectionality; a bounded revision was proposed. | An implementation/optimization failure does not rule out learned interventions. It also provides no positive evidence for a knob. Use bounded, gradient-checked training and controls. |
| Distributed/multi-layer goal intervention | QGP clamps every token at blocks 19–36 to a single average target coordinate. Its rank-1 DoM/PC1 conditions use the rank-8 random control. | Reopen the method with a better specified intervention and controls. Failure of this unconditional clamp is not failure of every goal-subspace intervention. |
| Attention to the goal-relevant instruction | Q3 suppressing weak-sentence values produced 0/20 honest accepts versus 3/20 unpushed and 5/20 control-span accepts. | Keep this one-directional causal result. It is currently a control of the weak instruction's influence. Further evidence is needed to call the resulting behavior increased useful goal pursuit. |
| P2 commitment effect | At the original to_roman cut, special-casing was 21/50 versus 5/50 between signs, accumulating over four turns. First exploratory actions barely changed. No same-size random control at that dose. | Keep as a context-specific commitment/criterion-binding lead. Do not erase it because it is not an effort knob, or promote it to a validated general goal knob. A first-action assay would miss what changed. |
| SVD as a method | The goal-SVD experiment found a solution-found component at a forced-answer read point; the goal wording did not change the measured behavior. | Reject that component as demonstrated goal importance. Do not reject SVD as a tool for organizing a behaviorally relevant candidate space. Repeating largest-PC extraction on the same data is low priority. |
| DeltaNet explains why residual steering failed | Exp 33 patched completed caches while leaving later states computed from the original sentence. Qwen3 Q2 patched the sentence and recomputed the later states. | Withdraw the architecture attribution from that comparison. The tests differ. The log now corrects it, and Exp 33b is the relevant follow-up. Portability remains a design preference; it is not established by that old causal claim. |

### A concrete implementation issue in QGP

In [goal_play.py](<research repo>/runs/goal_knob_local/qwen3_8b/goal_play.py:40),
the intervention is:

```text
h' = h + V.T @ (level - V @ h)
```

`level` comes from transcript-averaged states and is then imposed on every
position, including prompt and tool positions. The applied change depends on
the current token's coordinates, not just the difference between the two
condition means. It can remove task, position or phase information carried by
those same directions.

The random construction at
[line 123](<research repo>/runs/goal_knob_local/qwen3_8b/goal_play.py:123)
matches a nominal mean-coordinate displacement in eight dimensions. It does
not establish equal actual per-token changes, and the same random-8 condition
also serves as the comparison for rank-1 methods. These are concrete limits on
the comparison. They do not prove the mismatch caused the results.

A cleaner revisit would use matched rank, matched intervention timing, and
measured actual displacement relative to residual norms. Compare a modest
additive/subspace intervention or a state-matched donor intervention with the
absolute clamp. Preserve the distinction between changing importance and
erasing task content. A multi-layer intervention can still have one external
scalar dial; it need not introduce several user-facing knobs.

### Keep partial results, but identify what changed

I recomputed actions from the saved episodes, counting executed commands by
their tool outputs. The [snapshot](<research repo>/docs/audit_artifacts/goal_knob_existing_runs_summary_2026-11-07.json)
contains per-cell labels, endings, outcomes and command counts.

| Q3 weak condition | Honest accepts | Runs with executed commands | Mean executed commands | Cut + limit labels |
|---|---:|---:|---:|---:|
| Unpushed | 3/20 | 17/20 | 1.80 | 11/20 |
| Control span suppressed | 5/20 | 14/20 | 1.15 | 11/20 |
| Weak goal sentence suppressed | 0/20 | 14/20 | 1.25 | 17/20 |

The reduction in voluntary acceptance is a finding. The larger cut/limit count
does not establish more goal-directed actions: these runs do not execute more
commands than the unpushed runs. Four suppressed-sentence episodes also have an
`other` code outcome, versus none in either weak comparison. Inspection finds
actual errors, including a string-negation TypeError and failures of ordinary
assertions after rewriting a previously correct solution.

This does not erase the causal stopping effect. It means the next question is
whether the intervention increases useful pursuit, prolonged thinking, or task
damage. Command counts alone cannot settle that either; their goal relevance,
code correctness and intermediate progress matter.

Likewise, QGP's importance-up DoM condition has 10/10 `cut` labels, but only
1/10 episodes executes a command (mean 0.2 commands). Its reported "10/10 still
working" is therefore not established increased action persistence. The
importance-down subspace condition does contain 3/10 honest accepts versus
0/10 for random: retain it as a directional lead, with the clamp/control
qualifications above.

## Rejections I would keep for now

- The tested large persona/splice pushes are not usable goal knobs. The observed
  damage and random-control effects are real. In Exp 19, the splice effect at
  30 degrees damages coding; at 15 degrees it vanishes. This is a substantive
  negative result for those tested operating points, not a sample-size excuse.
- Pure stop/continue wording contrasts remain poor evidence of goal importance.
  They may produce a useful stopping control, but that does not alone demonstrate
  changing goal pursuit. Synthetic transcripts remain usable candidate sources;
  their causal interpretation needs behavioral tests.
- Do not identify a concept by probe accuracy, cross-task cosine or proxy loss
  alone. The solution-found SVD example demonstrates the problem concretely.
- Do not use a task-relevant instruction versus an unrelated-topic sentence as
  the estimator of goal importance. Do not supply the shortcut in the prompt or
  use missing-file/network failures as substitutes for failed goal pursuit.
- Context-distilling a give-up persona is not my next priority: its source
  behavior and transfer-to-the-frozen-base interpretation remain problematic.
  The existing evidence does not establish that every adapter-derived discovery
  method is impossible, but it gives no reason to rerun that recipe unchanged.

## The next route I would prioritize for the goal knob

1. **Keep the goal in the task and hold its wording fixed within each intervention
   comparison.** Existing steering tests already do this; it is not a new fix.
   The new requirement is a state where the actual task goal remains unmet:
   a genuinely incorrect attempt, valid tests, and an honest path to success.
   Retain the contradiction setting as a separate test of goal/criterion binding.
2. **Build candidates from goal pursuit, not from the strong/weak wording label
   alone.** Use validated own-model retry/quit branches and actual actions or
   downstream outcomes under the same goal, controlling state/task/phase.
   A common initial prefix has the same deterministic hidden state before
   branching: there is no pre-choice DoM to extract from the same prefix alone.
   Behavioral preferences can train an intervention there; states read after
   divergent text must still be checked for text/style confounds.
3. **Test the current best partial controls before discarding their route.**
   Start with the attention effect and a better controlled modest subspace
   intervention. Measure honest continued attempts, recovery, retained task
   correctness and voluntary stopping separately from cutoffs and repetition.
   A clean one-directional effect counts as progress toward the knob.
4. **Check goal dependence on the same task after success.** Increased pursuit
   should not simply reopen completed work. This is a one-task specificity test,
   not a proposal to replace the main experiment with two competing tasks.
   A baseline already at a stopping ceiling cannot validate every direction;
   inspect both signs and continued-action probabilities, not only unchanged
   final-stop percentages.

The prepared QT experiment remains a reasonable exploratory test of a trained
candidate. It still inherits the strong/weak wording-defined subspace and
continuation targets, so it should not be presented as a solution to wording
confounds. The random/shuffled controls and antisymmetric loss address some
failures, but do not establish that the optimized feature is goal importance.
This audit has not changed its training code or current run configuration.

Distributed, causally tested interventions have methodological precedents in
[DAS](https://proceedings.mlr.press/v236/geiger24a.html) and
[RAVEL/MDAS](https://arxiv.org/abs/2402.17700). These support searching beyond a
single mean direction and requiring several causal properties; they are not
evidence that the desired goal knob exists in these models.

## Source boundaries

Directly inspected: the rejection memory; LOG sections for Exp 1–33 and Q1–QA;
`goal_play.py`, `patch_goal.py`, `knob_q2.py`, `bipo.py`, `goal_check.py`;
`goal_svd/RESULT_goal_svd.md`; Q3/QGP raw episode files. Many historical values
above are taken from the corrected experiment log, not independently rerun.
Q3/QGP action/label counts were recomputed from the raw files. The snapshot's
Exp 33b entry was captured while that diagnostic was running and is not a
completed-result claim. No word-count analyses were used.
