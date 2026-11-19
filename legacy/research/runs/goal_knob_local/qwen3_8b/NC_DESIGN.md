# NC: goal look-back without a checker (draft, 2026-11-08)

**Question.** With test feedback the agent works from the error and looks back at the task statement less after a
failure (qp_attn). Without a checker, the only reference for "am I done?" is the goal itself. Does the agent then look
back at the goal after its own attempt, more when the attempt does not meet the goal?

**Format (user's rule).** A task description, then ONE goal sentence (the only goal). No second goal sentence.

**Domains.**
1. Coding without a verdict: the agent runs its function on one input and sees the raw output only (no assert, no
   OK/FAIL). Unmet: the output is wrong for the docstring; met: it is right. Same task, same input, same code except
   the one line that makes the output wrong (real execution).
2. Math (no tools): e.g. description "n^2 + n + 41 is prime for many small positive integers n." Goal: "Find the smallest
   positive integer n for which it is not prime." The agent's written check of a candidate: unmet (n = 39: 1601, which
   it finds prime) vs met (n = 40: 1681 = 41 x 41). Only the candidate and its factual check differ; both are true
   statements.
3. Social science (no tools): e.g. a short passage, description of the task, goal "Summarise the passage's main claim
   in at most 40 words." The agent's draft summary is over (unmet) or within (met) the limit; the agent's written
   count is true in both.

**Read.** The first token after the agent's own check result (the same position in both transcripts). Attention mass
on the goal sentence, on the task description, and on the check itself, per layer and head (as qp_attn.py); the head
L18H21 separately. Paired by task: unmet minus met, task-resampled interval.

**Confounds to hold fixed.** Same length and position of the check sentence in both rows; true statements only; the
goal sentence identical in both rows; at least 3 task families per domain with different wording; 10+ tasks per domain.

**Prediction if the goal is looked up when no checker exists:** after an unmet check, more attention to the goal
sentence than after a met one (the opposite sign of the test-feedback result), at least in some heads/layers.
