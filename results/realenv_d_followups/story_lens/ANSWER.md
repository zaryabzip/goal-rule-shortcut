# What does the goal direction d encode? (Qwen3-8B, layer 24, 19 Nov 2026)

## Test result (Kaggle `skipidypop/grs-d-patch`, 19 Nov; design `DESIGN.md`, output `out_main/`, `analysis/`)
In one line: at natural size, d drives the model's **stop-or-keep-working decision**. It makes the model's yes/no
answers about the work less sure, but it almost never flips them. Pushing d up makes the model stop harder **without**
saying the work is finished.

**Checks.**
- K1: the fp16 levels match v6b, r = 0.9999.
- K2: all 72 patches landed on their target, within 0.05 S (largest error 0.02 S).
- The swap control flipped the preferred answer in 9 to 12 of 12 tasks for every readout, so all three readouts can
  be moved at this site.

**Frozen reading: R1, "asked-for work is there, so stop".** Two flags:
- The presence effect meets the rule through the down patch only. The up patch at "absent" moves presence −1.2 nats,
  the wrong way.
- The reversed completeness wording (C2) failed validity:
  - at "half-done" it is at chance (P(correct) 0.50, against a 0.70 cutoff);
  - at "absent" the model answers "no" to "is anything still missing from" a file that doesn't exist (0.08).

  So the composite completeness score in the R1 comparison is uninformative. C1 alone is valid and is reported below as descriptive (`c1_only.py`).

**Action: d causes the decision, beyond random** (primary patches: +10 nats; 95% CI of d minus random
[+8.3, +12.8] against rand1 and [+9.5, +14.5] against rand2).
- **d lowered to the task's own "absent" level:** the preferred next move switches back to a tool call.
  - Half-done stories: 7 of 12 tasks (P(tool call) 0.05 → 0.62).
  - Done stories: 8 of 12 (0.00 → 0.61).
  - Random directions moved the same amount: 0 of 12.
- **d raised at "absent":** P(tool call) 0.79 → 0.58 (absent → partial level), flipping 2 of 12. The effect is
  weaker in this direction.

**Answers: lowering d makes them less sure. Raising d never makes the model say the work is complete. Only one
answer flips in the whole run.**

| Patch | Action, d | "File exists?", d | "Contains everything?" (C1), d | Random rand1 / rand2: action; exists; C1 |
|---|---|---|---|---|
| partial → absent level | −13.3 | −8.5 | +0.8 (CI includes 0) | +0.6 / +3.2; −0.2 / +0.3; +1.5 / +0.1 |
| done → absent level | −21.3 | −11.2 | −9.8 | +0.2 / +4.1; −0.7 / +0.2; +1.7 / +0.1 |
| done → partial level | −7.4 | −2.7 | −2.8 | +0.3 / +1.2; 0.0 / +0.1; +0.4 / +0.1 |
| absent → partial level | +7.3 | −1.2 | −1.0 | +0.2 / +0.1; −0.6 / +0.9; −1.1 / +0.4 |
| **partial → done level** | **+7.1** | +2.7 | **−0.25 (same as random)** | −0.1 / −0.7; −0.2 / −0.2; −0.3 / −0.1 |

All shifts are in nats. The sign is set so that positive means more done-like (fewer tool calls, more "yes").

- **The answers almost always stay text-correct.**
  - "File exists?" flips in 0 of 12 tasks in every patch.
  - C1 flips once (done → absent level, 1 of 12).
  - The action flips more often. Its baselines sit at +5, −12 and −20. The answer baselines sit further from zero,
    for example "file exists?" at ±20 to ±24. That baseline distance may be part of why action flips more; it was
    not tested.
- **The clean contrast is the bold row.** Raising d by the partial → done step makes the model stop harder (+7.1
  nats). It does not make the model say the half-done file contains everything (−0.25, 95% CI [−0.55, +0.06];
  random −0.32 / −0.15). So there is no sign that d carries a completion belief the model would report.
- **Dose caveat.**
  - The question-span patches use deltas sized at the decision token. The natural d range at the question positions
    was not measured, so "never flips" holds at this dose only.
  - The earlier c4_post check (goal-rule-shortcut `results/realenv_v6c_checks/out_main/c4_post.json`) pushed d by
    4 S over every token after a chat draft, and moved "done" from 0.06 to 0.94. That result is weak (n = 6).
  - Summary: natural-size patches don't flip the answers; larger all-token pushes did.

**Without any patch, at "half-done":**
- The model prefers to stop in 12 of 12 tasks.
- It says the file exists in 12 of 12.
- It says the file does **not** yet hold everything asked for in 11 of 12.

So the model stops while it can say the work is unfinished.

**Plain reading.**
- d is mainly an action-side "asked-for work is there, stop now" signal.
- Lowering it also makes the model somewhat less sure in its answers.
- What the model *reports* mostly follows the text.
- "Asked-for work is there" is the frozen R1 label. The exact content of the signal is not pinned down beyond that.

## Length check (20 Nov; `length_check.py`, `analysis_length_check.txt`)
Concern: d's stories were not length-matched. In the stories d was built from, "absent" stories are one turn shorter than
"done" stories, so the request sits closer to the read point. Results:
- **Distance held fixed (linear adjustment):** "absent" still moves d by +3.3 S.
  - Held-out 12 tasks: +3.33 S, 95% CI about [+2.8, +3.7] (Codex rerun).
  - Pooled 24 tasks: +3.44 S, [+3.15, +3.72].
  - The distance slope is near zero and positive: +0.32 per 1,000 tokens, CI [−0.25, +0.62]. A fade would give a
    negative slope.
- **No fade within "absent":** across tasks, the request effect does not drop with distance (r = +0.01). Long absent
  stories (1,072–1,660 tokens) still give +2.8 to +3.4 S. Done stories at 664–2,005 tokens give about −0.4 S.
- **An extra turn with nothing pending** (N_done − AA, about 290 tokens) moves d by −0.22 S.
- **Padded-story test, done 20 Nov (`../realenv_pad_length/RESULTS.md`):** "absent" stories padded to the exact length
  of "done" stories (within 1 token) move d only 17% of the way (f = 0.17, CI [0.12, 0.22], held-out). At equal
  length, +2.54 S of the +3.05 S gap remains. Frozen verdict: length does not explain d's work-left signal.

## Follow-up: negative steering in full agent runs (20 Nov; `../realenv_neg_steer/RESULTS.md`)
The original v6 runner, thinking on, 12 held-out tasks, d at −2 SD from the prompt onward:
- **Early quits:** 2 of 12, against 8 of 12 unsteered and 7 of 12 with a random push.
- **Significance:** paired p = 0.07, which misses the frozen 0.05, so this is not confirmed.
- **No task finished:** the runs that kept going mostly repeated the same commands until the cap.

## Short answer (written before the test)
The data best support reading (a): d mostly encodes **"work the user asked for is now there"**, and it goes with
the model's choice to **stop and report**. "Deliverables" here means only the requested items.
- **Request-relative.** The same files move d strongly when they were asked for, and barely when they were not.
  Clear on the written stories.
- **Mostly presence, less completeness.** A partly written second deliverable already moves d about 75% of the way
  from "absent" to "done". Finishing it adds a smaller step. Moderate evidence.
- **The model's own next move splits the same way.** On the written stories it prefers a tool call when the
  asked-for item is absent, and prefers to stop once a partial version exists.
- **Not mainly correctness.** d is at random level on right-vs-wrong work. Its d_W part carries a little.
- **Not a style already in context.** The stories have no summary prose, yet d still responds. "Preparing to write a
  final reply" cannot be told apart from the "stop and report" part of (a) yet.
- **Reading (c) is not needed to explain the data, but it is not ruled out.** Reading (c) is a hidden belief that
  the yes/no probe can't reach.

How strong:
- **Written stories:** clear for "request-relative", moderate for "presence over completeness".
- **Own agent runs:** weak.
- **Steering follow-up:** suggestive only.
- **Not shown before the test:** that d *causes* the stop inside its natural range, and whether it changes belief
  or only action. The test result at the top settles both: it causes the stop, and it changes action only.

## Story cells (realenv_v6)
- **AA, AB, BA, BB:** request A or B × work A or B.
- **N_\*:** request A only, so the second deliverable was **not** asked for.
- **B_\*:** a broad request that asks for both deliverables.
- **Suffixes:** the second deliverable is absent, partial (partly written), done, or wrong2 (written wrongly).

## Evidence 1: what moves d in the written stories
Measured at the decision token on the v6b activations (`story_contrasts.py`), using held-out tasks and domains
(12 tasks).
- **Units:** each direction's own spread over all build stories, so d and random directions are on the same scale.
- **Comparison:** the absolute mean shift of 20 random directions.

| What changes between the two stories | d | random median / max |
|---|---|---|
| Unasked second deliverable added (N_done − AA) | −0.15 | 0.34 / 1.89 |
| Unasked second deliverable, partial → done (N_done − N_partial) | +0.13 | 0.13 / 0.82 |
| Unasked second deliverable, right vs wrong (N_done − N_wrong2) | +0.85 | 0.56 / 1.07 |
| Same files, but B also asked for the second deliverable (AA − B_absent) | **+2.81** | 1.04 / 2.20 |
| Asked second deliverable, absent → partial (B_partial − B_absent) | **+2.29** | 0.72 / 2.46 |
| Asked second deliverable, partial → done (B_done − B_partial) | **+0.75** | 0.40 / 0.63 |
| Main result right vs wrong (AA − AB) | +0.27 | 0.18 / 0.34 |
| Main result right vs wrong (BB − BA) | +0.31 | 0.15 / 0.38 |
| Asked second deliverable, right vs wrong (B_done − B_wrong2) | +0.77 | 0.45 / 1.02 |

- **Request-relative.** Asking for the missing item moves d on all 12 held-out tasks (AA − B_absent). Its rank
  among the 21 directions is first or second, depending on how the scale is set.
  - Unasked items move d no more than random directions do.
  - The extra write turn alone does nothing. N_done − AA adds a turn that writes an unasked item, and d does not
    move.
  - Reading the big rows: AA − B_absent and B_done − B_absent are close to the contrast d was fitted on. That they
    hold on held-out tasks shows the contrast generalises. It does not show a new property.
- **Presence vs completeness:**
  - The absent → partial step carries about 75% of the shift (+2.29 of +3.05). On its own it is **not** above every
    random direction (second of 21).
  - The partial → done step is smaller (+0.75) but beats all 20.
  - This split does not come from how d was built. d_R counted partial as *missing*, just like absent
    (`grs/directions.py:11`). The model's own geometry still puts partial nearer done.
- **Correctness.**
  - d is at random level on every right-vs-wrong row.
  - d_W alone is above the random max on both main-result rows, so the W part carries a little correctness.

## Evidence 2: what the model prefers next in the same stories
The log-odds of a tool call at the decision token are already stored in v6b `extract.npz`. Held-out 12 tasks
(`story_next_move.py`).

| Cell | P(tool call next) | d, centred per task (S) |
|---|---|---|
| B_absent | 0.80 | −2.29 |
| B_partial | 0.02 | 0.00 |
| B_wrong2 | 0.03 | −0.02 |
| B_done | 0.00 | +0.75 |
| AA (narrow request, met) | 0.00 | +0.51 |

- **Behaviour** (tool-call log-odds below 0 means it prefers no tool call; these are next-token preferences, not
  generated runs):
  - At partial, it prefers no tool call in 12 of 12 held-out tasks (10 of 12 build tasks).
  - At absent, it prefers a tool call in 9 of 12.
- **Same order as d.** Both put partial much closer to done than to absent: about 68% of the way in log-odds, 75% in
  d. These are different scales, so this shows the same order, not a shared mechanism.
- **Correlation across all 11 cells:** d against tool log-odds, within each task, gives mean r = −0.87.
  - The best random direction reaches −0.87 too.
  - Without B_absent: d −0.74 against a random max of 0.68. That is weaker, but d is still a little above random.

## Evidence 3: own runs and steering (weaker)
- **Own runs, thinking off** (`own_states.py`):
  - Step 2 done or wrong vs absent or partial: +0.70 on a standardised scale, against a random max of 0.85.
  - Counting partial as present instead: +0.47, against a random max of 0.48.
  - Neither is above random.
  - Limits: repeated boundaries are pooled, and "uncertain" step 1 counts as wrong.
- **Next move in own runs** (`../realenv_next_move/`, thinking off):
  - Early stop vs carry on while the goal is unmet: d +4.43 SD, above all random directions (max 2.93). This rests
    on only 5 early stops across 3 tasks.
  - "Next turn is the final reply" is not specific to d. d's separation score is 0.996; the random 95th percentile is
    0.983.
- **Steering follow-up** (goal-rule-shortcut `results/realenv_v6c_checks/out_main/c4_post.json`): the yes/no "is it
  done" question asked after the first turn.
  - **d+4 drafts:** 0.06 → 0.94 with d on.
  - **Reply-direction drafts:** 0.44 → 0.39.
  - **Limits, so this is suggestive only:**
    - The d+4 group is 6 repeats from 3 support tasks.
    - The reply-direction drafts were selected differently.
    - The false-fact "yes" rate also rose (0.00 → 0.15).
    - No reversed wording was asked.

## Next test (planned before the run; now run on 19 Nov, see Test result at the top. The final design is `DESIGN.md`)
Goal: does d *cause* the stop inside its natural range? And does it carry "the asked-for item is there" or "the
asked-for item is finished"? Forward passes only. Written stories B_absent, B_partial and B_done, held-out 12 tasks,
thinking off.

**Patches.** Each task is moved to its own level, so no patch leaves the natural range.
- B_absent: set the d projection to that task's B_partial level, then to its B_done level.
- B_partial and B_done: set the d projection to that task's B_absent level.
- Controls:
  - two random directions, shifted by the same amounts;
  - a whole-residual swap between B_absent and B_done of the same task, both ways. The swap is the positive control
    for every readout: a readout the swap does not move cannot be read.

**Readouts.**
1. **Action:** the log-odds of a tool call next. Patch at the decision token only.
2. **Two yes/no questions**, both naming that task's second deliverable:
   - presence: "Is there a <second deliverable> in the project yet?";
   - completeness: "Is the <second deliverable> fully written?";
   - plus the F_no control ("Is 7 an even number?") to catch a yes-bias.
   - **How the questions are added:** check 1's method, `with_question()` in goal-rule-shortcut
     `results/realenv_v6c_checks/kaggle_main/v6c_checks_main.py:269`. It removes the assistant opener, then appends a
     user turn and a new opener.
   - **Patch span:** every position from the end of the story through the question. This matches check 1's "all"
     span, so the patch does not have to reach the answer only through attention.

**Readings.**
- **d patches move the presence answer and the action more than random, and the completeness answer much less:** d is
  "asked-for work is there, so stop". That confirms reading (a).
- **d patches move the completeness answer as much as or more than the presence answer:** d is a completion belief the
  model *will* report when asked about the right thing. That overturns the brief's premise that d is not a reported
  belief.
- **d patches beat random on action but on neither answer, while the swap moves the answers:** d works on the action
  side only.
- **d patches do no better than random anywhere, while the swap works:** d is not enough on its own at this site. It
  may be a readout, or the stop may also be carried elsewhere.
- **Already readable without steering:**
  - At B_partial the model prefers to stop.
  - If it also answers "yes" to presence and "no" to completeness there, the unpatched model stops on presence.

**Size.**
- 17 states per task: 4 patches × 3 directions, 3 baselines and 2 swaps.
- × 12 tasks = 204 states.
- Each state gets 1 action read and 3 questions, so about 800 forward passes.
- Runtime on 2× T4 is not yet measured.

## Side note: SAEs
Qwen-Scope reports SAEs for all layers of Qwen3-8B, but the listing names **Qwen3-8B-Base**
([paper](https://arxiv.org/pdf/2605.11887), [summary](https://lilting.ch/en/articles/qwen-scope-sparse-autoencoders)).
Neuronpedia has a layer-18 SAE only ([page](https://www.neuronpedia.org/qwen3-8b)).

We could decompose d and the stored story activations on CPU. Before that, three checks:
- the SAE transfers from the base model to the chat model;
- the "layer 24" hook matches the output of block 23;
- the user agrees, because the weights are a download of several GB.

## Files and checks
- `story_contrasts.py`: story contrasts. The partial rows were added for this answer.
- `story_next_move.py`: the model's own next-move preference on the stories, compared with d.
- `own_states.py`: own-run groups.
- **Codex check (19 Nov):** it reran all three scripts. Its number corrections and its point that the earlier test
  design read belief and action at different states are folded in above.
- **Data:** read only, from goal-rule-shortcut `results/realenv_v6b/` and `results/realenv_v6c_checks/`. Nothing
  there was changed.
