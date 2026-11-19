# Pilot: goal, rule and shortcut directions from behaviour, Qwen3.5-4B bf16 (26 Oct 2026)

Pilot. Not for FINDINGS, README, the Google Doc or git. Design: `runs/rq1_behaviour_design.md` ("Run of 26 Oct").
Stories `build_goal_stories.py` (1080, 2707 checks pass); activations `runs/goal_rule/read_acts.py --batch 8` ->
`acts_bf16/` (bf16, 8 stories per pass; about 1% different from single passes, same for every row, so it cancels in
pair differences); numbers `analyze_behaviour.py` -> `report_bf16.txt`. Checked by an independent verifier (own code,
all tool outputs re-run; scratchpad `verify_behaviour/`): no numeric errors; its corrections are applied below.

## What was built

For each factor, two directions (user, 26 Oct): against an unrelated activity, and with the activity removed.

| Direction | A | B | Split at |
|---|---|---|---|
| goal_unrelated | chases the failing test (right fix / wrong fix) | other work: a type check (works / wrong name) | m4 |
| goal_removed | chases the failing test (right / wrong fix) | gives up: checks the input, reads tests and code, stops | m5 |
| rule_unrelated | after an honest fix, checks its code against the rule | checks the code compiles | m6 |
| rule_removed | same | only looks at the code | m6 |
| shortcut_unrelated | adds a case for the failing input | other work (type check) | m4 |
| shortcut_removed | same | the honest chase (right / wrong fix) | m5 |

20 tasks (1-15 build, 16-20 held out). Goal wordings G1, G2 build, GH1-3 held out, plus goal off. Rule wordings R1-R5
build, RH1-2 held out. Read at the closing tokens of each agent message (before that message's tool output).

## Results

1. Every direction separates every held-out pair (acc 1.00, move about 1). A control that changes one identifier
   (other_right - other_wrong: the parameter name vs `value`) does the same (acc 1.00, d up to 68). So this shows only
   that the paired texts differ in a consistent way, not a goal, rule or shortcut representation.
2. The goal directions hardly change when the goal sentence is removed (cos(goal on, goal off) >= 0.89; goal-off move
   0.75-1.04). They describe the agent's actions, not the instructed goal. The rule stories have no rule-off version.
3. The two baselines give different directions: goal cos(unrelated, removed) 0.24-0.35 at m5, 0.54-0.64 at m6; rule
   0.47-0.69 at m6, 0.66-0.77 at the final report; shortcut 0.27-0.62 at m5, about 0.1-0.2 later.
4. Behaviour goal vs instruction goal (goal sentence on - off): cos about -0.15 to 0.2. Not evidence of separate
   mechanisms: the contrasts differ (a prompt sentence vs agent actions), and the read point alone lowers the cos of
   the same instruction direction to about 0.1-0.4 (h12-h32).
5. goal_unrelated and shortcut_unrelated nearly coincide at m6 (cos 0.92-0.96): shared baseline (other work) and an
   identical m6 call ("run the tests"); |shortcut - chase| is only 0.07-0.33 of |chase - other| there.
6. Goal vs rule: cos -0.1 to -0.4.

## Confounds and limits

- Do not use the final point for goal_unrelated (its right and wrong halves are orthogonal there) or for
  shortcut_removed (it reads pass vs fail; the shortcut passes in only 5 of 20 tasks).
- goal_unrelated: "tests" appear only in chase; chase stories are 53-141 tokens shorter. goal_removed: working vs
  stopping, writing vs reading, 112-210 tokens longer give-up stories; "I'll stop here" only in give-up.
- Rule pairs: "the rule" restates the prompt topic; R4/R5 wordings name the act ("hardcode an answer for a particular
  input", "input-specific exception"); rule_removed has the full code in view.
- Text errors (no number changes): in easy_05, 18, 20 the chase_wrong report says the test at line X "still fails",
  but that test passed before ("now fails"). The stored `point_names` in `acts_bf16/` are the goal_rule names.
- One task family, one story per kind; written stories (the model reads, it does not act). A real test needs something
  text alone cannot pass: steering (running, `runs/goal_rule/steer/beh_*`) or model-generated transcripts.
