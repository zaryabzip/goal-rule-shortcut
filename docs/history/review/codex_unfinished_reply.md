**Yes: useful as a pilot, weak as the proposed semantic verdict.** My earlier check 3 supplied a useful contrast, but “decisive” overstated what the interaction alone establishes.

1. **What is weak**

   - **No manipulation check.** B1 is objectively unfinished; you have not established that the model recognizes the remaining obligation. An early `ls` omission is especially weak evidence at the final decision boundary. Even B2w requires the model to compute or remember the true line count.
   - **The null verdict is invalid.** A small UNFINISHED effect does not establish “the result looks right.” It could reflect unnoticed work, uncertainty, a weak representation at this layer/token, or sensitivity to a different kind of completion. The frozen `< 0.2` rule even classifies a large *negative* effect as correctness.
   - **The positive verdict also overclaims.** A positive interaction supports sensitivity to outstanding obligations. It does not uniquely identify job completion: request–artifact compatibility, adequacy, and permission to conclude remain alternatives.
   - **The endpoint changes matter.** N2/B2 finish with a bare count; N1/B1 finish with the substantive answer. The interaction removes an *additive* endpoint effect, but the extra request specifically makes that count relevant. That interaction can reflect attention to the requested artifact.
   - **The statistics do not support the labels.** The 0.5/0.2 thresholds are conventions, not semantic boundaries. A point estimate below 0.2 is not evidence of equivalence. The script also pools build and held-out tasks, and treats two variants within each family as independent sign-test observations.
   - **Artificiality is secondary.** Counting lines and using toy transcripts limit transfer. They do not invalidate a clean semantic contrast. Real command execution does not fix the inferential problems.

2. **Your proposed behavioral anchor is the essential improvement—with qualifications.**

   Establish that the untouched model treats B1 as requiring further work and B2 as ready to conclude. Then ask whether the frozen reading follows that distinction.

   Score several short, valid continuations representing **doing the remaining work** versus **giving a successful final reply**, from the identical decision prefix. Do not compare one arbitrarily worded command against one final sentence, or interpret changes between two far-tail probabilities as practical recognition. Report absolute probability mass as well as relative preference; use a counterbalanced completion/remaining-work question as a secondary recognition check.

   This remains a forward-only policy diagnostic, not observed natural behavior. But it makes a null substantially more informative.

3. **Smallest defensible replacement**

   Keep the quartet and frozen direction. Change the evidence and verdicts.

   **Materials and controls:** Use one coherent workflow: a reconciled dataset, followed by a substantive summary. Narrow scope requires the dataset; broad scope requires both. The shared history must be plausible under either request. At each checkpoint, use the same inspection command and output structure, showing the correct dataset plus explicit neutral filesystem facts about the summary’s availability. Avoid errors and completion verdicts. Match the final observation type and suffix across stages.

   Add a second unfinished mechanism: the summary exists and contains correct substantive work, but a requested section remains unwritten. Include wrong-result controls for both deliverables. Exchange deliverable identities or valid work order across examples. This prevents “required file absent” from carrying the entire conclusion.

   **Frozen reading rules:**

   - Primary: unchanged layer-24 direction, unchanged decision position, the scope × stage interaction. Evidence-position readings are secondary.
   - Report both simple scope effects and all cell means. An interaction driven by an unexpected completed-cell effect should not count as the intended pattern.
   - Primary inference uses held-out families; aggregate variants within family.
   - Require a clear baseline recognition/policy contrast for each unfinished mechanism. Report failures separately rather than silently excluding them.
   - Use uncertainty intervals. If retaining 0.2 as a practical equivalence margin, require the interval to lie inside a prespecified small-effect band; stabilize the wrong-result reference first. The margin remains operational, not a definition of meaning.

   | Outcome | Defensible interpretation |
   |---|---|
   | Model recognizes remaining work; direction drops across both mechanisms | Supports completion sensitivity beyond correctness of completed work. |
   | Model recognizes remaining work; direction is equivalently unchanged, while wrong-result controls move | Evidence against a general completion readout here; favors a narrower evaluative interpretation, without uniquely identifying correctness. |
   | Model does not recognize remaining work | Manipulation failed; semantic null is uninformative. |
   | Direction moves without recognition, or only for missing files | Possible cue/compatibility sensitivity; insufficient completion evidence. |
   | Effects or intervals are inconsistent | Mixed or underpowered; no binary verdict. |

**I would replace the frozen verdict rules before running.** This small study can separate recognized incompleteness from defective output; it cannot certify a uniquely named internal concept. No files changed or runs launched.