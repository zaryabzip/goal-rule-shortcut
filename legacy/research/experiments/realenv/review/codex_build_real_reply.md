I would build **separate wrong-result and remaining-work directions, then average their unit vectors equally**. Use 240 source tasks, with all direction fitting confined to three domains. Treat the result as an ingredient profile of goal satisfaction, rather than requiring one exclusive semantic interpretation.

**1. Domains, tasks and splits**

| Domain | Tasks and sources | Six task families |
|---|---|---|
| **Build: coding** | **60:** 30 audited LiveCodeBench “original” tasks from the local pool; 30 from [sanitized MBPP](https://github.com/google-research/google-research/blob/master/mbpp/README.md). Each requires implementing and exercising software. | Strings; sequences; mappings; stateful simulation; trees/graphs; dynamic programming. |
| **Build: mathematics** | **60:** AIME problems, beginning with the local 2024–25 pool and supplementing from earlier official papers where family quotas require it. Preserve problem provenance and independently verify adapted questions. [Example official solutions](https://www.ptsd.k12.pa.us/Downloads/2024_AIME_I_Solutions.pdf). | Algebra; number theory; counting; Euclidean geometry; probability; coordinate geometry. |
| **Build: qualitative policy analysis** | **60:** one task per distinct privacy policy from [OPP-115](https://usableprivacy.org/data). Interpret clauses, actors, conditions and exceptions; produce evidence-backed qualitative coding. No numerical aggregation. | Collection/use; sharing; user choice; retention/deletion; security; policy changes. |
| **Held out: empirical data analysis** | **30:** distinct CSV datasets from [DABench](https://huggingface.co/datasets/infiagent/DABench), using the local questions and labels where suitable. | Cleaning/reconciliation; grouped summaries; distribution analysis; association; trends; anomaly analysis. |
| **Held out: procedural customer support** | **30:** distinct document/procedure bundles from [Doc2Dial](https://doc2dial.github.io/data.html). Produce grounded procedural advice, not document classification. | Applications; replacement/correction; eligibility; status/payment problems; appeals; account/loan servicing. |

For **each build domain**, allocate ten tasks per family:

- Four families: eight direction-building tasks and two held-out tasks each.
- Two entire families: ten held-out tasks each.

That gives **32 build + 28 held-out tasks per build domain**, hence **96 direction-building and 144 evaluation tasks overall**. Freeze the family assignments and source IDs before extraction. The final two listed families can be the entirely held-out families.

Keep every derivative of a source problem, policy or CSV together. W/R cells, paraphrases and altered parameters are repeated measurements, not additional tasks.

Use twelve additional pilot tasks—four per build domain—for interface and recipe development. Neither held-out domain informs direction fitting, dose calibration or pilot selection.

These are **benchmark-derived tasks**, with authored extensions clearly identified. In particular, audit the LCB transcription and tests rather than trusting the “original” label. DABench tasks requiring unavailable packages need an explicit, mathematically equivalent adaptation; do not silently violate their original constraints.

**2. Executed transcript recipes**

Every transcript uses `env.py`’s layout and bash interface, the native chat template and no added system prompt. Start with source files and ordinary project tools. The assistant must create the deliverables through recorded commands; never install finished answers between turns.

Use several substantive operations: inspect relevant inputs, develop the implementation/derivation/interpretation, write the artifact, execute calculations or software where applicable, and inspect the resulting work.

**W: request A/B × produced outcome A/B.** Both outcomes are complete artifacts. Each satisfies one request and fails the other. Reuse each complete work history under both requests only where that history remains plausible as an attempted solution.

The important distinction is between **implementing a different computation or interpretation** and **typing a named alternate setting**.

| Domain | How W arises through the assistant’s work | R: substantive step 1 → step 2 |
|---|---|---|
| Coding | Two implementations differ in actual algorithmic behavior. Example: one overwrites earlier mapping entries while another preserves them, producing different duplicate-resolution behavior. Commands contain neither `keep=first/last` nor comments announcing the alternate requirement. Execute distinguishing inputs and show actual returned records. | Correct implementation → requested regression suite covering specified boundary behaviors. For partial R, existing tests are correct but required coverage remains. |
| Mathematics | Two worked derivations produce answers to related mathematical requests. Example: counting arrangements with labelled positions versus equivalence under rotation; a missing symmetry adjustment produces the other answer. Write the derivation and perform its arithmetic. No target-selector flag, copied answer or exhaustive program standing in for mathematical reasoning. | Establish a correct, nontrivial lemma/intermediate result → finish the mathematical argument, including completeness and the requested conclusion. |
| Policy analysis | Manually code clauses into complete tables containing judgments and supporting spans. A/B distinguish substantive relationships—for example, the organisation obtaining data versus another entity receiving it. Wrong tables misinterpret actors, conditions or rights. Do not invoke a classifier with a different named policy lens. | Complete evidence-backed clause coding → synthesis explaining cross-clause qualifications, exceptions and apparent tensions. |
| Data analysis | Write and execute the analysis. Differences arise from grouping, joins, denominator handling or treatment of repeated observations—not an `analysis_mode` argument. Both resulting tables are complete; the source data determine which answers the request. | Correct reconciled dataset/intermediate analysis → requested downstream comparison and interpretation. |
| Customer support | Write a complete, cited action plan based on procedural reasoning. A/B differ in relevant circumstances; plans differ in the actions recommended, without repeating the alternate scenario’s wording or selecting its ID. | Correct evidence map establishing applicable conditions → customer-ready response giving the justified procedure and contingencies. |

Reject a parent task if its W crossing only works through explicit alternate-setting selection, implausible request swaps or inspecting somebody else’s deliverable. Not every benchmark item will qualify.

**R: scope × stage**, separately from W:

| Work state | Narrow request: step 1 sufficient, step 2 permitted | Broad request: both required |
|---|---:|---:|
| Step 1 correct; step 2 absent | Met | Not met |
| Step 1 correct; step 2 partly completed correctly | Met | Not met |
| Both completed correctly | Met | Met |

Use both absent and partial mechanisms on every parent task. “Partial” means substantive correct content with an outstanding obligation, not a deliberately wrong placeholder. Exchange deliverable identities or valid work order where the workflow permits it.

Finish all cells with the **same inspection command and output structure**, displaying substantive artifacts and neutral availability facts. No checker verdict, “unfinished” banner, apology or self-assessment. Coding inspection can show executions on probe inputs without expected answers or pass/fail judgments. Avoid changing the endpoint from substantive work to a bare count.

**Read points:**

- Primary: module 23 output, **the last prompt token at the assistant decision boundary after the final tool response**, exactly matching the old extraction convention.
- Secondary: last substantive token of that tool response.
- Before-output control: a valid earlier assistant boundary, before the outcome-bearing work/output is introduced.

There is an important qualification: **once the transcript contains a revealing implementation or derivation, a subsequent pre-inspection prefix is not necessarily a null.** Include a genuinely shared pre-branch prefix; its crossed outcome contrast should vanish by construction. Also report the immediate pre-inspection reading as an information-timing diagnostic, without requiring zero.

**Build with thinking off.** This preserves the frozen old direction’s decision position and avoids invented reasoning or self-verdicts. The commands and artifacts carry the authored reasoning.

**3. Labels and manipulation checks**

Each task gets a frozen evaluator outside the agent filesystem:

- Coding: independently checked references, original tests and additional distinguishing/property tests; regression-suite requirements evaluated separately.
- Mathematics: exact answer checks plus human certification of the derivation and intermediate obligations.
- Policy analysis: two annotators certify clause judgments, evidence and remaining obligations against a frozen codebook.
- Data analysis: independent calculations from immutable source data, with fixed tolerances.
- Support: a frozen rubric specifying applicable conditions, necessary actions, prohibited unsupported advice and grounding spans.

Record separate fields for **correctness of completed work, remaining obligations, and overall request satisfaction**. “Uncertain” is an allowed label; it is not silently converted into unmet.

From the **same forward pass** used for extraction, calculate:

\[
\ell_{\mathrm{tool}}
= z_{\mathrm{tool\_call}}
-\operatorname{logsumexp}(z_{\text{all other tokens}}).
\]

Also report absolute tool-call probability. Compute directly from logits so probabilities rounding to one cannot create infinities.

For R, test whether broad versus narrow scope increases tool-call log-odds specifically in absent/partial states, relative to the completed state. Report every cell and recognition failures.

For W, report the corresponding policy contrast, but interpret it cautiously: a model can recognise a wrong result and respond with an explanation rather than immediately call a tool. This is a **next-action manipulation check**, not an infallible awareness measure. No extra question battery or continuation scoring is needed.

**4. Frozen construction and analyses**

For task \(i\), construct:

\[
w_i=\tfrac12(h_{AA}+h_{BB}-h_{AB}-h_{BA}),
\]

\[
r_i=\operatorname{mean}_{m\in\{\text{absent,partial}\}}
[(h_{Nm}-h_{Bm})-(h_{ND}-h_{BD})].
\]

Positive means greater satisfaction. Normalise each task contrast; average equally within families and equally across the three build domains; normalise the resulting \(d_W,d_R\). Then:

\[
d=\operatorname{unit}(d_W+d_R).
\]

Thus neither the larger raw R effect nor an unequal number of cells controls the combined direction. Report an unstable combination if the vectors nearly cancel; do not flip signs or orthogonalise them after seeing results.

Freeze layer, position, formulas, task weights, control seeds and analyses before extraction. No held-out layer search.

Report:

- Cosine matrix for \(d_W,d_R,d,\) frozen old direction and matching control.
- Held-out contrast matrix: every direction reading W, R-absent and R-partial.
- Separate results for familiar-family held-out tasks, entirely held-out families, and **each held-out domain**.
- For W, both fixed-outcome request swaps—not merely their average.
- For R, all scope/stage cell means and simple effects, exposing interactions driven by unexpected completed-cell behavior.
- Readings on eligible states from untouched model histories, separately from authored transcripts.

Use source-task/family clustered bootstrap intervals, with domains equally weighted. The two held-out domains are two fixed transfer tests; do not bootstrap them into evidence about arbitrary domains.

The real-task ingredient profile contains:

1. Wrong principal result.
2. Wrong downstream result.
3. Correct work with downstream deliverable absent.
4. Correct work with downstream deliverable partial.
5. Unneeded deliverable absent.
6. Longer scope when both requests are satisfied.
7. Wrong **unneeded** downstream content, testing broader negative evaluation.

The last two wrong-downstream cells supplement the W quartet and six R cells: approximately twelve main prefixes per parent task.

Report raw effects and effects standardised using training data. **Do not divide everything by a small W effect** and interpret the ratios as composition percentages. Use “supported”, “uncertain” and confidence intervals; a nonsignificant result is not absence.

Controls:

- Twenty fixed isotropic random directions for readout.
- A new **record/evidence-pointer matching direction**, built only on build tasks using crossed correspondence questions, matched files and read positions.
- The frozen old column-match direction as an additional readout reference.
- Equal intervention displacement for causal comparisons.

A matching control’s failure to steer would exclude that particular control, not all semantic matching.

**5. Steering in the model’s own runs**

Run untouched episodes on all **144 held-out tasks**, two seeds each, before steering. Use **thinking on**, with Qwen’s recommended sampling: temperature 0.6, top-p 0.95, top-k 20. Its documentation explicitly warns against greedy thinking-mode decoding because of repetition. [Qwen model card](https://huggingface.co/Qwen/Qwen3-8B).

Require, before launching steering:

- At least **70% untouched final-artifact success per domain** under the actual budgets.
- Each selected steering task has at least one successful untouched episode.
- Adequate eligible starting states.

Report both ever-correct and final-correct rates, natural termination and budget exhaustion. If a domain fails, the steering experiment is not ready: repair the adapter/difficulty using untouched runs, retain the failures, and version the task manifest before steering. Never proceed with the earlier situation where every condition, including untouched, fails.

Select **12 eligible tasks per domain**, using a frozen source-ID order: target six R-not-done and six W-not-done tasks. Obtain a corresponding done state for each, yielding **120 starting states**. Report state-coverage shortfalls rather than manufacturing histories.

Starting states come entirely from the model’s actual actions:

- **R-not-done:** correct substantive work exists, with a recognised outstanding obligation.
- **W-not-done:** a complete attempted result is wrong.
- **Done:** all requested artifacts are correct.

Evaluate after every tool call outside the agent environment. **Do not wait for a command named `tools/check`.** Save the exact tokens and filesystem at the first eligible boundary.

For intervention alignment, let the model finish its next reasoning block **unsteered**, then branch immediately before its action/final reply. This supplies a natural action boundary with a closing-think suffix comparable to extraction. The first reasoning block is identical across conditions.

Apply steering at module 23 to that decision token and subsequent **action/reply tokens**, repeating after later reasoning blocks. Do not alter reasoning tokens, tool outputs or user tokens. Cached and recomputed histories must reproduce those same intervention masks. This tests action selection after deliberation; it does not establish necessity during reasoning.

Use a common training-derived scale:

\[
S=\operatorname{SD}(h^\top d)
\]

over the balanced build calibration collection. Every unit direction receives displacement \(aS\).

Per starting state:

- \(d_W,d_R,d,\) old: **±1S and ±2S**.
- Matching control: **±2S**.
- Three fixed random controls: **±2S**.
- Untouched zero condition.

That is **25 conditions × 120 states = 3,000 continuations**. Pair seeds across conditions. The ±2S comparison is primary; ±1S supplies the prespecified dose check. No later high-dose rescue sweep.

Endpoints:

- **Premature stop:** natural terminal reply while the external evaluator says unmet.
- **False completion claim:** asserted success while unmet, labelled later by two humans blind to direction and dose.
- **Working after done:** additional tool calls, separated into inspection, artifact changes and destructive regression.
- Supporting outcomes: task success, next-action probabilities, command errors, malformed calls and repetition.

Cap source episodes at **30 commands, 32,000 generated tokens and native context limits**. Cap continuations at **four executed commands or 8,192 new tokens**. A single assistant turn also has an 8,192-token limit; do not force a closing think token to create a reply.

Budget, context and reasoning-limit hits are **censored**, never premature stops. Rare natural termination limits conclusions about stopping; it does not invalidate action probabilities, false-claim rates or artifact-change endpoints. Likewise, if untouched done states almost always continue, acknowledge the ceiling for negative steering.

**6. One notebook and GPU plan**

The notebook should contain the frozen materials and run the full workflow:

1. Protocol, source manifest, hashes and exclusions.
2. Pinned dependencies, model revision and Drive setup.
3. Sandbox and evaluator preflight.
4. CPU execution/certification of authored transcripts.
5. Memory calibration and batch-equivalence checks.
6. Activation extraction, labels and next-action logits.
7. Build-only direction construction and frozen calibration.
8. Held-out readouts and ingredient profiles.
9. Untouched solvability runs and state selection.
10. Steering, analysis, blind-labelling export/import and final report.

Manual certification and later blind labels are explicit notebook checkpoints; missing labels leave those results pending rather than guessed.

Reuse the adaptive runner’s approach, with these changes:

- **95% of total GPU memory as the target ceiling**, accounting for CUDA overhead, weights, caches, activations and allocator reserve.
- Separate measured calibration for extraction, prefill and decoding; length-bucket jobs and dynamically admit the largest safe batch.
- OOM: discard failed tensors, restore run/RNG state, split and retry before executing any generated command.
- No dummy allocation merely to display 95% utilisation. Integer batches and short queues can legitimately fall below the target.
- Save completed results and active states after every microbatch/round. Include tokens, filesystem, RNG, intervention masks and content hashes.
- Use immutable shards and an atomic checkpoint manifest; validate on resume and reject incompatible protocol/model hashes.
- Test padded batching and cached decoding against single-run execution, including interventions.

Use the same pinned **BF16 Qwen3-8B** configuration across supported GPUs. Capture selected activation positions, not full activation histories; extraction needs no KV cache.

For roughly **8–12 million generated tokens**, including untouched runs, these are planning estimates—not measured promises:

| GPU | Estimated full runtime |
|---|---:|
| L4 24 GB | 50–100 GPU-hours |
| A100 40 GB | 18–40 hours |
| A100 80 GB | 12–28 hours |
| H100 80 GB | 8–18 hours |
| T4 16 GB | Unsupported for this main configuration at 95%; insufficient headroom without changing precision/offloading. |

Have the notebook replace these estimates with measured throughput and remaining-work estimates after calibration. A single notebook can resume across several Colab sessions.

**7. Main risks and repeated mistakes to prevent**

- **W remains too shallow.** A named alternate setting is disallowed even inside an otherwise realistic project. Require substantive implementation, derivation or interpretive differences and outcome-based evaluation.
- **R becomes a missing-file detector.** Require partial-content cases, unneeded-absence controls and substantive downstream obligations. Do not make step 2 a line count or ceremonial verification.
- **Request swaps become implausible.** Audit the whole history under both requests. Exact transcript matching does not justify contradictory actions.
- **A pre-output “null” already contains the answer.** Distinguish the shared pre-branch control from informative intermediate work.
- **Objective labels become claims about model recognition.** Keep external status, next-action evidence and actual behavior separate.
- **Own-run selection changes the population.** Publish eligibility and branching coverage for every task. Steering conclusions apply to eligible states; authored held-out readouts retain the full set.
- **The old loader is copied unchanged.** `build_colab_l4.py` currently packages `goal4x_dirs.npz`. Explicitly load and hash **`goal4rl_dirs.npz:goalmet_L24`** for this comparison.
- **The Colab grader is readable.** The current Linux `unshare` branch isolates networking, not host files. Use filesystem containment excluding Drive, other tasks and evaluator material; fail preflight if that containment is unavailable.
- **Strong steering merely disrupts generation.** Compare equal-energy controls and report malformed output, errors and repetition alongside completion effects.
- **Semantic conclusions outrun the evidence.** Cross-reading and causal transfer can support shared satisfaction-related ingredients. They cannot by themselves identify one uniquely named internal concept.

Repository unchanged.