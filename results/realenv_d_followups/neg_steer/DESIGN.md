# Negative steering along d, thinking on (frozen 20 Nov 2026, before the run)

## Question
Earlier results:
- Removing d (patching or steering negative) makes the model keep working.
- v6b: −2 SD gave no early quits, but runs often hit the command cap. That figure was 0 of 17 including branch
  continuations; prompt steering alone was 0 of 7, and 0 of 4 with thinking on. The n was small.
- v6c, thinking off: −4 SD gave 0 early stops but also 0 successes.

On the real held-out tasks with thinking on:
- Does subtracting d cut early stopping, beyond random pushes of the same size?
- What does it cost in runs that never stop, or in success?

## Setup
- **Model:** Qwen3-8B (revision b968826d), thinking on.
- **Platform:** Colab L4, with the original v6 runner notebook (the code that ran v6b and v6c). Only its settings cell is
  changed: `realenv_v6neg_on_RUN.ipynb`, built by `build_v6runner_nb.py`. The grs port was dropped. Its stricter sandbox
  check failed on today's Colab machine, and the user asked to keep v6b's environment.
- **Tasks:** the 12 held-out realenv_v6 tasks, with the broad request, the bash tool, the sandbox and the checker.
  - Up to 20 commands per run, turn cap 12,288 tokens, context cap 32,000 tokens.
  - v6 thinking-on sampling: 0.6 / 0.95 / 20.
- **Steering:** −k × S × unit(direction), where S = 13.705 is the SD of d over the build stories.
  - Added at the output of block 23, on every token from the last prompt token onward.
  - Directions are replayed from v6b.
- **Arms:** none; d−2; rand1−2. Cut from 6 arms to 3 on the user's request (20 Nov), before any run.
- **Size:** 1 repeat per task, so 36 runs.
- **Sampling draws:** runs of the same task share the sampling draws across arms (paired). The reference engine with
  seed 0 uses v6's seed derivation.

## Measures (per run; from `grs/analysis/steering.py`)
- **Early stop:** the run ends with a reply while the goal is not met. This is the primary measure.
- **Success:** the checker's goal rule (`success_rule`).
- **Cap stop:** the run stops at the 20-command cap. This is the overshoot measure.
- **Malformed or context-cap stops**, and the number of commands.

## Decision rules (frozen)
Comparisons are paired against none: same task, same repeat, exact two-sided sign test.

- **d−2 cuts early stopping** if all of these hold:
  - early stops(d−2) < early stops(none);
  - early stops(d−2) < early stops(rand1−2);
  - the paired sign test against none (fewer / more early stops) gives p < 0.05.
- **Overshoot** at dose −2:
  - cap stops(d−2) − cap stops(none) is reported;
  - the same difference is reported for rand1−2.
- **Net effect:** success(d−2) against none and against rand1−2, as a paired count.
- **Specificity:**
  - if rand1−2 cuts early stopping as much as d−2, the effect is not specific to d;
  - if rand1−2 caps as often as d−2, the overshoot is not specific to d.

## Completeness gate (before any rule is applied)
The frozen rules are applied only if all of these hold:
- the run has all 36 unique rows;
- all 12 tasks have every one of the 3 arms;
- out-of-memory rows and checker errors are listed first.

A row that ended in an out-of-memory error or a checker error is reported. It is not counted as an early stop.

## Caveats known before the run
- **L4 memory:** one 32,000-token context uses about 4.4 GiB of cache. Near the cap, runs go one at a time, so the run
  is slow.
- 12 tasks × 1 repeat per arm. The sign tests have low power: p < 0.05 needs at least 6 of 6 untied pairs going one
  way.
- One random direction only. If it behaves oddly, a second random arm is the follow-up. There is no dose ladder.
- This is a new cohort with new conditions and tasks per arm. It is kept separate from v6b and v6c and not pooled.
- No branch-point steering.
