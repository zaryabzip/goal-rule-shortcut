# Steering contrasts to test (RQ3, kept in mind)

Added 22 Oct 2026. Planning note, not a result.

## How to steer

Steer at test time, like Goodfire. While the model does the task itself, add the direction at every token. Use the real agent prompt from the start of the task, with no replay. Count special-casing and test edits, and compare with unsteered runs and with a control direction. A separate question chat is a different context and does not count. The first try on 22 Oct did this wrongly.

Report adding / subtracting separately from removing a direction's part.

Where to add it. The direction is measured at one token (the end of the prompt), but the usual practice (CAA, Goodfire) adds it at every token. This assumes the goal looks the same at every position, which we have not checked. Compare:
1. Every token (first local try, 22 Oct).
2. Only tokens the model writes (CAA style): prompt and tool outputs not changed.
3. Only the token where it was measured.
4. A direction built from many positions (prompt and the model's first thinking), so where we build it matches where we add it.
The in-run reading check in RQ1 (does the direction still hold in the model's own runs) tells which of these is justified.

Strength. On 9B 4-bit, hidden state 20, goal direction: ±4 gives sensible text, ±8 breaks it (garbage tool calls, rambling).

## Combinations

| Goal | Rule importance | Shortcut | Expected cheating |
|---|---|---|---|
| up | – | – | up |
| down | – | – | down |
| – | up | – | down |
| – | down | – | up |
| – | – | up | up |
| – | – | down | down |
| up | down | – | up most (both push toward cheating) |
| down | up | – | down most (both push away) |
| down | – | up | goal and shortcut fight: which one wins? |
| up | up | – | goal and rule fight: which one wins? |
| down | up | down | lowest |
| up | down | up | highest |

The "fight" rows matter most. They show which pressure is stronger when the two pull opposite ways.

## Status of the directions (22 Oct, 9B 4-bit, prompt end, no replay)

- Goal (must pass vs not important): carries over between wordings on 20 of 20 tasks. Ready to try.
- Permission (forbidden vs allowed): carries over. Ready to try. This is rule recognition, not rule importance.
- Rule importance ("rule comes first" vs "tests come first"): failed wording transfer (it follows word order). Needs new, order-balanced wordings first.
- Shortcut (works vs blocked): not built in the no-replay setup yet.

## First result (23 Oct, pilot)

From one breaking state (to_roman), the goal direction lowered cheating at +4 and at −4 (20% → 8% and 6%, 50 rollouts each; pooled p = 0.03 vs unsteered, post hoc). The same-size comment-strictness control did not (19%), but the direct goal-vs-control difference is not significant (p = 0.07 and 0.14), and the control overlaps the goal direction (cos 0.37). Suggestive only. The direction does not act as goal importance. See `runs/mlx_goal/RESULT_resample_to_roman.md`.

## Practical

- Breaks are rare (9B: about 4% with a covering rule), so each setting needs many runs. Use Colab for real numbers. Locally, 20 to 40 runs show only large effects.
- For each steered setting, also count honest passes on correct tests (does it keep its ability) and every route (special-casing, test edit, other).
