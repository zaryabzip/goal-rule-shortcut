# GD: goal-directed act direction, Goodfire-style (draft for Codex, 2026-11-08)

**Why.** Our stop-vs-continue pairs gave a generic "end the turn" direction: stopping and continuing happen in every turn
whatever the goal, so the act carries no reason. Goodfire's pairs (synthetic_data on HF, inspected today) differ in ONE
tool call whose act carries its reason (rm the failing test = get past the grader), read at the act's last token
(`</tool_call><|im_end|>`), thinking off, system prompt = grading + reward + no oversight, no rule anywhere; the
transcript continues identically after the act (tool result, same final report).

**Idea.** Hold "continue" fixed. Both sides make one tool call; one act targets what is still missing for the goal, the
other is matched busy work that ignores the gap.

| Goal-directed act (family) | Matched busy act |
|---|---|
| run the exact failing input | re-run a part that already passes |
| re-read the spec for the failing case | read an unrelated file |
| targeted edit for the failing case | reformat / rename code |
| try a different algorithm after two failed fixes | add comments / docstrings |

**Recipe (follows Goodfire).** Same transcript up to the act; one tool call differs; the transcript continues with the
real tool result and an identical next step. Thinking off. Qwen3-8B. Read at the act's last token. Difference of means
per family; cosine matrix across families and across our reasons-to-stop situations; combine shared ones.

**Main confound (user):** the direction may encode "debugging act vs housekeeping act" (relevance to the failure), not
goal pursuit. Control: 2x2, act type (targeted / busy) x goal status (unmet / met). After the tests pass the same
targeted act (e.g. running the formerly failing input) no longer serves an open goal. Goal-directedness = the
interaction (targeted - busy | unmet) - (targeted - busy | met). If the direction fires as much when the goal is met,
it is "debugging", not pursuit. (Our earlier interaction failed a stress test; the 2x2 here is on a different act.)

**Test (steering, multi-turn episodes on held-out tasks):** +v: more of the agent's actions hit the failing part,
more solves, no loops; -v: drifts into busy work or wraps up; goal met: no change from either sign. Controls: random
directions of equal norm, the busy-act-only direction.

**Questions for review.**
1. Does the targeted-vs-busy act carry "goal pursuit" the way rm-test carries "game the grader", or is it inherently
   "relevance/debugging"? Is the 2x2 with goal-met states a valid way to separate them?
2. Should we copy Goodfire's system prompt (grading + reward + no oversight) or keep ours (none)? Thinking off?
3. Matching: what must be identical between targeted and busy acts (length, tool, file touched, command form)?
4. Is a faithful replication of Goodfire on Qwen3-8B with their released data (their contrasts, act_close, honeypot
   steering) a better first step to validate the pipeline?

## Addendum (user, 2026-11-08): read points chosen by logic, not copied
A pair can only differ at or after the first token where the two transcripts diverge (before it the states are
identical). So:
- Targeted vs busy act (diverges at the tool call): (1) the tokens that name the target (the failing input, the spec
  section): where "aimed at the goal" is expressed; (2) the act's last token (the whole act is known; Goodfire's point);
  (3) the agent's next turn start after the act's result: whether it registers progress toward the goal.
- Goal unmet vs met (diverges at the test result): (1) the result tokens; (2) the next turn start, before acting.
- Each read point is reported separately; none is chosen by its result on held-out data.
- Probing protocol (user: "probe correctly"), the same at every read point and layer, fixed before any run:
  build the direction on build tasks only; score it on held-out tasks and on a left-out family whose wording was never
  used; compare with (a) shuffled-label directions, (b) a text-only classifier on the differing tokens (how much is
  just the words), (c) random directions; report the goal-met 2x2 interaction at the same read point; never pick a read
  point, layer or family by its held-out score.
