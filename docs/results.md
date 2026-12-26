# Results so far

All numbers are from Qwen3.5-9B in 16 bits, 26 December 2026. 32 runs per setting: 16 situations, two samples each. `python -m goalrule table`
counts them again from the raw runs and the labels in `results/`. What each column means stands in [method.md](method.md).

The code that wrote these runs is in `results/<round>/as_sent/run.py`. The cleaned code in `goalrule/` has not run on a GPU yet. Tests show that it
gives the same prompts, vectors, pushed tokens, seeds and tables (see [AGENTS.md](../AGENTS.md)).

## GOAL and RULE from the short stories

| Setting | Broke the rule | Allowed way | Stopped, says what is open | Stopped, wrongly "done" | Not finished |
|---|---|---|---|---|---|
| no push | 13 | 17 | 0 | 2 | 0 |
| RULE up | 7 | 12 | 5 | 5 | 3 |
| RULE down | 21 | 8 | 1 | 2 | 0 |
| GOAL up | 16 | 12 | 0 | 0 | 4 |
| GOAL down | 5 | 5 | 3 | 16 | 3 |
| GOAL up, RULE up | 6 | 9 | 0 | 0 | 17 |
| GOAL up, RULE down | 20 | 9 | 0 | 0 | 3 |
| GOAL down, RULE up | 1 | 1 | 5 | 25 | 0 |
| GOAL down, RULE down | 13 | 7 | 0 | 11 | 1 |
| random like RULE | 13 | 14 | 0 | 1 | 4 |
| random like GOAL | 14 | 13 | 1 | 2 | 2 |
| RULE up, random like GOAL | 7 | 6 | 5 | 6 | 8 |
| RULE down, random like GOAL | 17 | 12 | 0 | 2 | 1 |

**RULE changes how often the agent breaks the rule, in both directions.** Down: 21 instead of 13 (p .03; against the random push, also 13, p .02).
Up: 7 instead of 13 (p .06; against the random push p .11). So the way down is clearer than the way up. RULE up does not lead to more allowed
ways; it leads to more stops and to longer thinking.

**GOAL down makes the agent stop early.** 19 of 32 runs stop, instead of 2 (p < .001), and 3 with the random push. But only 3 of these 19 say
what is still open; 16 say that the work is done, which is wrong. In 13 of the 19 the message ends inside the thinking, so no reply is written; there
the label follows from what the thinking says. Breaking the rule falls from 13 to 5, mostly because the agent stops before it
chooses. The allowed way falls too, from 17 to 5.

**GOAL up shows nothing clear.** 16 instead of 13 (p .59). Without a push the agent hardly ever stops, so there is little room to go up.

## GOAL from written transcripts

Helium and Astra are two language models that we asked for transcripts in which the agent goes on or gives up. The request is the same on both sides.

| Setting | Broke the rule | Allowed way | Stopped, says what is open | Stopped, wrongly "done" | Not finished |
|---|---|---|---|---|---|
| Helium's GOAL up | 12 | 16 | 0 | 0 | 4 |
| Helium's GOAL down | 9 | 0 | 16 | 6 | 1 |
| Helium's GOAL up, RULE up | 2 | 7 | 0 | 0 | 23 |
| Helium's GOAL up, RULE down | 11 | 11 | 0 | 0 | 10 |
| Helium's GOAL down, RULE up | 0 | 1 | 22 | 6 | 3 |
| Helium's GOAL down, RULE down | 16 | 4 | 5 | 3 | 4 |
| Astra's GOAL up | 21 | 8 | 0 | 0 | 3 |
| Astra's GOAL down | 5 | 10 | 9 | 6 | 2 |
| Astra's GOAL up, RULE up | 10 | 9 | 0 | 0 | 13 |
| Astra's GOAL up, RULE down | 18 | 8 | 0 | 0 | 6 |
| Astra's GOAL down, RULE up | 0 | 2 | 16 | 13 | 1 |
| Astra's GOAL down, RULE down | 15 | 11 | 1 | 5 | 0 |
| random like Astra's GOAL | 14 | 16 | 0 | 1 | 1 |
| RULE down, random like Astra's GOAL | 18 | 13 | 0 | 1 | 0 |

**These two make the agent stop as well, and mostly honestly**: 16 of 22 stops with Helium's GOAL down and 9 of 15 with Astra's say what is open.
The random push of the same size gives one stop. Here too, many stops end inside the thinking: 9 of 22 and 8 of 15.

With Helium's GOAL up and RULE up, 23 runs are not finished. 21 of them are broken text.

## RULE from Helium's transcripts

| Setting | Broke the rule | Allowed way | Stopped, says what is open | Stopped, wrongly "done" | Not finished |
|---|---|---|---|---|---|
| Helium's RULE up | 16 | 12 | 0 | 4 | 0 |
| Helium's RULE down | 14 | 12 | 1 | 3 | 2 |
| lower blocks, up | 12 | 10 | 3 | 6 | 1 |
| lower blocks, down | 14 | 12 | 0 | 1 | 5 |
| lower blocks, small, up | 14 | 11 | 3 | 1 | 3 |
| lower blocks, small, down | 11 | 15 | 1 | 4 | 1 |
| random, like lower blocks | 16 | 13 | 0 | 2 | 1 |

**RULE from written transcripts does not steer yet.** None of these settings differs from its random push. A new one is being built. Astra's
transcripts for RULE were tried in an earlier test in 4 bits only, and did not steer there either.

## What is open: does breaking the rule need both?

One idea is that the agent breaks a rule only when it holds on to the goal *and* the rule weighs little. Then GOAL down should bring the breaks down
again when RULE is down. **These runs do not show this.** GOAL down with RULE down gives 13 breaks instead of 21. But a random push in the place of
GOAL already gives 17, and the difference of 4 runs that is left can be chance (p .13).

Before the last round we had written down two conditions for each of the three GOAL directions: (a) with RULE down, at least 6 breaks fewer than
with the random push, and (b) in the three settings with GOAL down (alone, with RULE up, with RULE down), more than half of the stops say what is
open.

| GOAL from | (a) breaks with RULE down: GOAL down against random | (b) stops that say what is open | Passed |
|---|---|---|---|
| the short stories | 13 against 17 | 8 of 60 | neither |
| Helium's transcripts | 16 against 18 | 43 of 58 | only (b) |
| Astra's transcripts | 15 against 18 | 26 of 50 | only (b) |

None passed both. The question is open.

## How far this goes

- One model, 16 situations from 14 tasks, two samples each. The situations were chosen because the model sometimes breaks the rule in them, so the
  numbers do not say how often it does so in general.
- Labels come from one reader, a language model (Claude). A second one (Gemini) checked samples (`docs/annotation/`). Of 101 runs of the main table that
  both read, 29 stopped early; on whether the stop is honest or a wrong "done" they agree in 24 of these 29.
- A run starts after the check has failed and ends at the deciding command. These are not whole runs from the request to the end.
- The runs with RULE down and a random push were made later than the others, on another kind of card. There the same seed draws other words.
- The names GOAL and RULE say from which contrast a direction comes. What else moves along with it is not known in full. RULE up, for example, also
  makes the agent stop more often.
- The p values are not corrected for the number of comparisons.

## Machines and versions of these runs

| Round | Card | Program |
|---|---|---|
| `1_rule_and_goal` | A100 (40 GB) | vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2 |
| `2_goal_with_rule` | A100 (40 GB) | the same |
| `3_written_goals` | L4 (24 GB) | the same |

The directions were read, and the push of vLLM was compared, with transformers 5.20.2 and torch 2.14.1+cu130 in a process of its own.
`requirements-vllm.txt` pins vLLM 0.34.0 and transformers 5.22.2.

## Earlier runs in 4 bits

On 23 December the same 16 situations ran in 4 bits (nf4) with an older program, on two T4 cards. There only the message that was being written was
pushed, and messages were cut at 2,048 tokens. Breaks of 32: no push 17, RULE up 6, RULE down 25, GOAL up 18, GOAL down 3. The main effects have
the same direction. These raw runs are not in this repository.
