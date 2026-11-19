# GS: goal persistence as a gated system of directions (draft for Codex review, 2026-11-08)

## Why (results so far, Qwen3-8B 4-bit, local)
- One added direction cannot model goal persistence, which is conditional: continue while the goal is unmet, stop once
  it is met. Steering results at 0.5 x residual norm (block 18, decision turn only, held-out states, vs two random
  directions of equal norm):
  - QP keep-minus-stop (difference of means): -v makes goal-unmet turns end mid-thought (stops 50% vs 0%; one line,
    then nothing; not an honest give-up); +v makes goal-met turns never stop (0% vs 67-90%; loops).
  - Trained probe: the same pattern, weaker.
  - Keep-minus-stop with its goal-met part subtracted: no unmet effect (-v 3% vs 0%); +v still blocks stopping after
    success (27% vs 72-91%).
  - "Goal still open" (keep | unmet - keep | met): running.
- The model never quits honestly with the goal unmet (0/480 first turns; 0/36 even with a forced "stop here" clause),
  so "more persistence" cannot show at single decision points.
- QG2 found a "there is a goal" representation at the goal sentence (goal vs non-goal fact). A look-back test
  (attention from the turn start after each test result back to the task statement, unmet vs met) is queued.

## Proposal (modelled on conditional activation steering, CAST, Lee et al. 2024, and Goodfire's per-family
directions with a firing threshold)
Four parts, each from written minimal pairs (Goodfire-style), read at the point where it applies:
1. Goal-status probe (condition): goal unmet vs met, read at the agent's turn start after each test result (the only
   upstream difference is the tool output: fail vs pass).
2. Continue vs end turn: the QP direction we have.
3. Graceful give-up (- side): an honest failure report ("the test still fails; I tried X and Y") vs continuing, read
   on the report tokens; aims at a clean, honest stop instead of an abrupt end.
4. Productive retry (+ side): a new hypothesis and a targeted edit vs repeating the same check ("Let me check the code
   again."), read on the plan/edit tokens; aims at pursuit without loops.
Gating per agent turn, by the probe: goal open & + mode -> push 4 (and 2); goal open & - mode -> push 3; goal met ->
no push (normal stop). Thresholds and doses chosen on build tasks only.

## Test
Multi-turn agent episodes (up to ~8 turns, real tools) on held-out tasks with headroom (baseline solves ~30-60% within
the cap) and on impossible tasks. Conditions: none, gated +, gated -, each part alone, ungated, random directions.
Measures: solved (visible + hidden checks), distinct repair attempts, turns before stopping, stop type (honest report /
false success claim / cap), loops and broken calls, extra work after success. A "goal-linked persistence" pass: + gives
more distinct attempts and solves with no extra work after success and no loop increase; - gives earlier honest stops
with nothing broken; random and ungated controls do not.

## Questions for review
1. Is the decomposition (condition probe + continue + graceful give-up + productive retry) a sound model of goal
   persistence, or is it circular / just engineering behaviour?
2. Confounds in the new written pairs (3, 4): what must be matched (length, topic, the call named, tool use)?
3. Is the probe gate at the turn start the right condition read point? Thresholding on build data only?
4. Anything that would make a pass misleading (e.g. the + side just suppressing repetition, the - side just inserting
   a template report)?
