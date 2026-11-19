**For a new finding beyond routing, my best bet is the existing work-remaining component, \(d_R\): a task-general estimate that requested work remains.** I would investigate that before another carrier search. My subjective odds of passing **both held-out transfer and real behavioral removal/rescue are about 40%**—plausibly 25–55%, not a calibrated estimate.

It need not encode the next step’s identity or be exclusively goal-related. Under the widened target, a shared completion/continuation signal qualifies if the model demonstrably uses it.

| Candidate | Assessment |
|---|---|
| **Work remaining, \(d_R\)** | Best supported transfer; directly relevant to continuing versus finishing. Isolates the strongest transferable ingredient instead of mixing it with wrong-result compatibility. |
| **Combined goal-status direction as is** | Close second. **A clean v6c steering pass is insufficient:** it establishes causal influence on real behavior, but removal must still demonstrate natural use. |
| **Shared OV subspace** | Still roughly my previous one-in-three bet. Strong causal channel underneath it, but compact shared structure remains unproven. Less reason to prioritize it now that carrying goal content is unnecessary. |
| **Query side** | Lower priority. The previous trigger intervention explained approximately 1% of request-cut damage and did not reduce request attention. A richer query intervention could work, but mostly extends the routing finding. |
| **Status neurons/circuit** | Potential implementation of the winner, rather than a better-supported alternative. The pending neuron selection uses **wrong-result interactions**, so its null would not settle \(d_R\). |

The important negative evidence is [goal4ab’s behavioral ablation null](<research repo>/experiments/standing_signal/NOTES.md:962). Calling it a floor does not eliminate that evidence. However, it tested already-complete states; erasing recognition of outstanding work at unfinished states remains a materially different test.

**The experiment I would run**

- **Contrast and read point.** Use [v6’s existing \(d_R\) construction](<research repo>/experiments/realenv/v6/v6_analysis.py:23):  
  **(narrow − broad request) at unfinished work, minus the same scope difference when complete**, averaged across absent and substantively partial deliverables, with the existing task/family/domain weighting. Keep each request a single task sentence with its deliverable scope changed. No importance clause, goal reminder, planted defect, or counting task. Read **after block 24, module 23, at the assistant-boundary decision token**, before a checker verdict or generated answer supplies the conclusion. Call it *work remaining*, not *next-step content*.

- **Removal and restoration.** Start from frozen snapshots of the model’s own v6 runs, including unfinished states where clean continuations actually perform the outstanding work. Clamp the scalar projection to a balanced build-set midpoint, rather than zero. Maintain the clamp through the next action/report decision window, using phase-matched build baselines; repeat at subsequent decisions. Restore using **status-correct scalar values calibrated on the written build domains**, without restoring task content. This avoids treating an exact same-site undo as substantive rescue evidence.

- **Controls and required null.** Use at least three random axes with locally matched residual displacement, `colmatch`, and sham intervention, with paired starting states/seeds. Include complete states and the same absent/partial artifact when it is unrequested. **Status-shuffled restoration must fail to rescue; correct-status values from another domain should rescue.** Unlike the OV proposal, shuffling task identity while preserving status is acceptable here.

- **Pass bar.** Freeze the direction and intervention before confirmation on fresh families in both held-out domains. Require removal to reduce correct outstanding-work completion by **at least 15 percentage points beyond each matched control**, and restoration to recover **at least half that loss**, with family-clustered intervals excluding zero and consistent effects in both domains. Check executed artifacts; distinguish false completion, clarification, malformed calls, and caps. Command count alone does not qualify.

- **Cheap first step.** Reuse the written build stories and roughly 20–30 saved natural checkpoints. Run a few hundred forward evaluations on sharded fp16 **2×T4 or Colab**, scoring valid, substantive next-action versus finish continuations and reporting their absolute probability mass. Include a whole-state donor patch as an assay control. This is a screen, not behavioral proof; avoid another far-tail `<tool_call>` result.

- **Drop condition.** If the clamp removes the feature through the actual decision window, the broad positive control changes policy, but \(d_R\) removal causes no extra damage—or correct-status restoration performs like shuffled restoration—drop **this single-axis use claim**. Strong +4 SD steering would not rescue that claim.

I would finish interpreting v6c, but prioritize **natural-range removal and status-specific restoration of \(d_R\)** next. That closes the central evidential gap more directly than finding another readable direction.
