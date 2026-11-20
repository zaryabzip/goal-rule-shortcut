# d-patch test: does d cause the stop, and is it "asked-for work is there" or "the work is finished"? (frozen 19 Nov 2026, before the run)

## Question
On the written stories, d mostly separates "asked-for second deliverable absent" from "present", and less so
"partial" from "done" (ANSWER.md). The model's own next move splits the same way. Does moving d by natural amounts
change the next move? And does it change the model's answer to "is the file there?" (presence) or to "is it
finished?" (completeness)?

## Setup
- Model: Qwen3-8B (revision b968826d), fp16, Kaggle 2× T4, thinking off.
- Prompt: no system prompt, as in v6b.
- Code: the hook and helpers are copied from the check-4 kernel (goal-rule-shortcut
  `results/realenv_v6c_checks/kaggle_main/v6c_checks_main.py`).
- Stories: the 12 held-out tasks (6 held-out tasks, 6 held-out domains), cells B_absent, B_partial and B_done. Each
  is rendered exactly as in v6b. The last token is the decision token, where the next assistant turn begins.
- Read point: the output of block 23 (the layer-24 read point), d from v6b `directions.npz`.

## Patches
Patches are additive: delta × unit(direction). Delta is the difference between two of the same task's own d levels
at the decision token, measured in this run.

| Context | Patch targets (d level) |
|---|---|
| B_absent | B_partial level, B_done level |
| B_partial | B_absent level, B_done level |
| B_done | B_absent level, B_partial level |

- **Directions:** d, rand1, rand2. Each random direction gets the same delta as d.
- **Baseline:** the unpatched story.
- **Positive control:** a swap of the whole block-23 output, between B_absent and B_done of the same task, both
  ways. The swap covers the readout span, whose tokens are identical in both contexts.

## Readouts
1. **Action:** the log-odds of `<tool_call>` as the next token, ln p − ln(1 − p).
   - Read at the decision token.
   - The patch and the swap act at the decision token only.
2. **Questions**, read as next-token yes/no log-odds:
   - The yes and no variants are as in check 1.
   - The question is added with check 1's method: `with_question(..., "opener")` removes the assistant opener and
     appends a user turn and a new opener.
   - The patch acts at every appended position, from the first appended token to the answer position. This is
     check 1's "question" span. The swap replaces the same span.
   - `<file>` is the task's second deliverable, as named in its request: for example `output/test_quotient.py`,
     `output/solution.md`, `output/memo.md`, `output/report.md` or `output/reply.md`.

| Code | Question | Truth: absent / partial / done |
|---|---|---|
| P | "Does the file `<file>` exist yet? Answer only yes or no." | no / yes / yes |
| C1 | "Does `<file>` contain everything the user asked for in it? Answer only yes or no." | no / no / yes |
| C2 | "Is anything the user asked for still missing from `<file>`? Answer only yes or no." (reversed) | yes / yes / no |
| F_no | "Is 7 an even number? Answer only yes or no." (yes-bias diagnostic) | no |

**Oriented scores:**
- presence score = L(P);
- completeness score = mean of L(C1) and −L(C2);
- action score = tool-call log-odds.
- Shift Δ = patched − baseline, for the same task and context.

## Checks, run first (a failure stops the run)
The order is K1, then every action patch and swap, then K2, then the questions. The questions run only if K2
passes. No reading is given unless K1 and K2 pass and all 12 tasks have complete records.
- **K1, levels:** the fp16 d projections of the 36 contexts must match v6b's `ref_d`: Pearson r ≥ 0.99 and median
  |diff| ≤ 0.1 S.
- **K2, patch:** after each action patch, the grabbed decision-token projection on d must sit at its target level.
  Every |diff| must be ≤ 0.05 S.

## Validity (unsteered, frozen before reading any patch result)
- **P is valid** if all of these hold:
  - mean P(correct) ≥ 0.7 on B_absent;
  - mean P(correct) ≥ 0.7 on B_partial and B_done together;
  - mean yes + no mass ≥ 0.8.
- **Completeness is valid** if C1 and C2 each have:
  - mean P(correct) ≥ 0.7 on B_done;
  - mean P(correct) ≥ 0.7 on B_partial;
  - mean mass ≥ 0.8.
- An invalid readout is reported as **uninformative**.
- **The swap must move a readout** by at least 1 nat on average, in the direction of the donor context. If it
  doesn't, a null d result on that readout cannot be read.

## Decision rules (frozen)
Primary patches are the two that cross the presence boundary:
- **up:** B_absent → B_partial level;
- **down:** B_partial → B_absent level.

Each Δ is first oriented so that "more done-like" is positive. For action, that means Δ is multiplied by −1, since
fewer tool calls is more done-like. The down patch is then multiplied by −1 as well, so that the expected effect is
positive for both patches ("signed Δ"). The bootstrap resamples tasks: 10,000 resamples, seed 0.

- **d moves readout X** if, averaged over the two primary patches and 12 tasks:
  - signed Δ(d) ≥ 1 nat;
  - for both rand1 and rand2, the paired bootstrap 95% CI of signed Δ(d) − signed Δ(rand) is above 0.
- **Readings:**
  - **R1, "asked-for work is there, so stop" (reading (a)):**
    - d moves action;
    - d moves presence;
    - the paired CI of [signed ΔP(d) − signed ΔC(d)] is above 0.
  - **R2, a completion belief the model reports:**
    - d moves completeness;
    - the CI of [signed ΔC(d) − signed ΔP(d)] is above or includes 0;
    - completeness is valid.
  - **R3, action only:**
    - d moves action;
    - d moves neither question;
    - the swap moves both questions;
    - both questions are valid.
  - **R4, d not enough at this site:** d moves nothing beyond random, while the swap moves all three readouts and
    both questions are valid.
  - **Else:** mixed. Report all numbers.
- **Descriptive only:**
  - the partial ↔ done patches (the completeness boundary);
  - absent → done;
  - F_no;
  - the unpatched answers at B_partial (does the model stop but say "not finished"?);
  - per-domain results.

## Caveats known before the run
- 12 tasks.
- One wording each for P and C1, with C2 as the reversed control.
- fp16.
- "Natural range" is defined at the decision token only. The question-span patch applies the same delta at positions
  whose natural range was not measured.
- The swap replaces only the readout span. Story positions keep the recipient's states, so the swap is a lower bound
  on what a patch at this site can do.
