Design review (read-only; no code). Repo: the current directory. Context: your previous reply
experiments/realenv/review/codex_meaning_reply.md (read it; this follows your check 3).

I wrote a quick test of what the frozen goal-met direction means and started it, then stopped it before any result
(the user: "sounds like a weak experiment, ask Codex"). Script with the frozen reading rules in its docstring:
experiments/standing_signal/goal_meaning_unfinished.py. In short: the main session's toy G stories
(experiments/grs_crossed), a second deliverable added (count.txt = number of lines in the source file); six stories per
task: N1/N2 narrow request (met, with/without count.txt present), B1 broad request with count.txt absent (not met,
nothing wrong), B2 broad met, B2w broad with a wrong count, W the original wrong-output cell. Primary: UNFINISHED =
(N1 - B1) - (N2 - B2) at the decision token vs the W gap; verdict "job finished" if UNFINISHED >= 0.5 x W gap and sign
test p <= 0.05; "the result I see is right" if < 0.2 x W gap.

The user's worry: the logic "if the reading drops when the second result is still missing, it tracks the job being
finished; if not, it is a 'the result looks right' signal" sounds weak.

Please judge bluntly:
1. Is this test weak, and why exactly? (Candidates I see: a null is uninterpretable if the model never registers that
   count.txt is missing - the only cue is its absence from `ls`; the second deliverable is artificial; the toy format;
   the asymmetry that only a positive result says anything; B2/N2 end on a different last output than B1/N1.)
2. What would make it decisive? E.g. anchoring on the model's own next move (teacher-forced log P of a tool call vs a
   final reply at the same decision token: if the model itself treats B1 as "work remains" but the direction does not
   move, it is not goal status; if neither moves, uninformative), a natural second deliverable, making the missing work
   evident in the outputs without an error, real-task format, more than one way of being unfinished.
3. If the right design is materially different, describe it (the smallest decisive version), with the reading rules,
   the controls, and what each possible outcome would mean. Cheap: forward passes only, local 4-bit.
Concise.
