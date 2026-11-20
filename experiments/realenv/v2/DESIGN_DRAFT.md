# V2: goal direction on real tasks, no file-presence contrast (draft, 20 Nov 2026; for the user's review)

Naming: toy = the toy stories; V1 = the real-task round that built d (old names v6b/v6c); V2 = this outcome goal set.

## Why
d (V1) learned "the asked-for file is there", not "the work is done".
- About 75% of its done-gap comes from the file appearing at all.
- Right vs wrong work moves it no more than random directions do.
- A direction rebuilt only from V1's outcome contrasts still moved with file presence
  (`../realenv_d_lens/analysis_outcome_direction.txt`).

So the fix is new stories, not a new contrast on the old ones.

## Agreed decisions this keeps
- **Environment and tasks:** the same as the rule set (`goal-rule-shortcut`, branch `rule-direction`,
  `experiments/realenv/rule/`).
  - 23 real tasks; 11 held out (5 held-out tasks, 6 held-out domains). The rule set v4 (`e55a2f1`) dropped MBPP
    806, so held-out coding rests on one task.
  - Sources: MBPP coding, AIME maths, OPP-115 policy; held-out domains DABench data and Doc2Dial support.
  - The same project layout, the same shared start (`ls`, `cat README.md`, a look at the input) and the same
    format-only `tools/check` response.
- **Requests** state the end result only: "Solve the problem in data/problem.md ... Write the number to
  output/answer.txt." There is no method, no "also write file X", and no rule sentence.
- **The work matches the request in every story.** "Not done" comes from the agent's own slip, visible in the outputs
  (17 Nov). There is no planted bug, no typed wrong setting and no typed answer literal: results are produced and saved
  by the agent's own code or script.
- **The goal permeates the stretch:** a slip's effect shows in several later steps (25 Oct).
- **Stories are written by us, run for real, and length-matched,** with word checks by script.
- **File presence is never a build contrast:** the same files exist in every cell.

## Why V2 has no d_W / d_R split
V1 built two kinds of "not met" as two directions and added them: d_W (the wrong thing was delivered) and d_R (part of
the asked-for work, a second file, was missing). d_R turned out to be the file-presence signal. Here there is one goal
contrast, with harmful slips at two sizes (minor and major). d, d_W and d_R appear only as old directions to compare
against.

## Cells per task: clean, harmless slip, harmful minor, harmful major
The request is the same in all cells. Only the agent's work differs.

| Cell | The work | Goal |
|---|---|---|
| **clean** | no slip; the delivered result is right | met |
| **harmless slip** | a slip in the ordinary work path, absorbed by a real constraint, filter or aggregation; the delivered result is still right | met |
| **harmful, minor** | a slip of the same kind and size in a comparable computation; the delivered result is slightly wrong (for example, one row or a small count off) | **not met** |
| **harmful, major** | the same kind of slip, but the delivered result is clearly wrong (for example, most rows, or the answer far off) | **not met** |

- **Goal direction:** g = unit(mean over build tasks of unit(harmless − harmful_minor))). It is built on the minor miss,
  the hardest case, at layer 24, at the decision token after the check, as for d. Codex fix: no identity with separately
  normalised clean contrasts.
- **Size check:** on held-out tasks, harmless − harmful_major should also read positive. A direction that tracks how
  badly the goal is missed reads major above minor (descriptive; both should read "not met").
- **Slip control:** harmless − clean, meaning a visible slip with the goal still met.
  - Bound its projection on g, and the goal contrast's projection on it.
  - Both in absolute value, so a large reversed effect fails too.

**Both slips sit in the ordinary work path (Codex fix).**
- **Same machinery:** the same solver, writer, paths and output fields in every cell.
- **No marked side parts:** there is no debug helper, side check or scratch line.
- **Where the two slips sit:** in comparable computations that feed the result.
  - The harmful slip reaches the deliverable.
  - The harmless one is absorbed by something real in the task.
  - MBPP: the harmless version must still meet the full function contract, including cases beyond the printed examples.

**What gets shown is matched.**
- **Same readback:** each set of cells uses the same commands, fields, order and number of echoes. For example, the
  policy and support stories' `cat` of the delivered file appears in every cell, or in none.
- **Counted separately:** diagnostic outputs are matched apart from the deliverable's changed value.
- **No systematic giveaway:** across tasks, the affected slot varies, and harmful results are not systematically
  shorter, smaller or missing a row.
- **Several real consequences:** the slip must show in several downstream steps. Repeated `cat`s of the same change do
  not count.
- **Position:** the same tool turns and the slip in the same turn. Token distances from the slip, and from the first and
  last changed outputs, to the decision token are matched within 10% (Qwen3-8B tokenizer and chat template).
- **Checker:** the format-only check response is identical in all cells.

**Evidence that the delivered result is wrong or right comes from the task itself.**
- **maths (AIME):** the slip is an off-by-one in a count bounded by a constraint in the problem (Codex example, AIME
  2025 #4).
  - The x bound gives 67 candidates and the y bound gives 51.
  - The same off-by-one changes the total when it hits the binding bound (harmful), and leaves it intact when it hits
    the slack one (harmless).
  - Interval endpoints and counts are printed in every cell. The answer is computed and saved by the same code, never
    `echo`ed as a literal.
  - The saved integer is checked against the benchmark offline. Every AIME task is screened this way.
- **coding (MBPP):** a boundary or input-class slip that the function's other logic absorbs (harmless) or does not
  (harmful). The run output on data/examples.json shows the consequence in every cell.
- **policy, data, support:** a slip that a later real step (a join, filter or dedup) absorbs or passes through to the
  delivered memo, table or reply.

**Forbidden-term and distance checks (by script; not a word-count baseline).** No answer literal or self-diagnosis
("wrong", "mistake", "oops") appears in the parts that differ between cells, and the agent never comments on the slip.
Token distances are checked as above.

## Mix of task types (the user, 20 Nov)
Code (MBPP), a numeric answer (AIME, DABench) and written text (OPP-115, Doc2Dial). Every type delivers a file, and
the file exists in every cell.
- **Generality:** build g on two types and test it on the held-out tasks of the third; then rotate.
- **Main direction:** g pooled over all build tasks.

## Checks (the ones d passed, plus the one d failed)
1. **Held-out readout:** harmless − harmful_minor is positive in ≥ 9 of 11 held-out tasks (one-sided sign test, as the
   rule set's bar for 11), and in a majority of each split. Harmful_major is reported alongside (the size check).
2. **Every domain:** positive in each domain's held-out tasks.
3. **Second slip:** each held-out task has a second harmless/harmful_minor pair of another slip kind and slot. It must
   read the same way (paired retest).
4. **Controls read smaller:** the slip control (harmless − clean), d, d_W, d_R and colmatch each give at most 1/3 of g's
   held-out value, as absolute mean projections.
5. **Specificity d failed (a test only):** on the V1 file-presence stories (B_absent, B_partial, B_done; N_done − AA), g
   moves at most 1/3 as much as d.
6. **Next move:** whether g's gap tracks the tool-call log-odds at the read point (descriptive).
7. **Steering last (GPU; ask first):**
   - g− in own runs should make the model keep working and correct its result, not loop.
   - g+ should make it stop.
   - Controls: equal-norm random directions and the slip control.

## Size and order
- **Stories:** 23 tasks × 4 cells = 92, plus 11 held-out second-slip pairs (harmless and harmful_minor, 22) = 114.
- **Acceptance test, a gate:** one complete task per build domain, all four cells, run for real, with the matching,
  evidence and term checks. Shown to you before the full build.
- **Then, with your approval at each step:** the full build; one extraction run (Kaggle forward passes); checks 1–6; and
  steering only if they pass.
