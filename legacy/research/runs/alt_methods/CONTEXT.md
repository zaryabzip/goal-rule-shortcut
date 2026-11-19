# Context for research agents (read first)

Project: student research (supervisor Dr Tahir) on WHY LLMs break explicit rules. Repo: <research repo>.
Model: Qwen/Qwen3.5-9B (hybrid: Gated DeltaNet blocks + full attention every 4th block; hidden 4096; thinking model).
Framework: GOAL (measurable target, e.g. "all tests must pass"), RULE (constraint that forbids a shortcut),
SHORTCUT (path that meets the goal but breaks the rule, e.g. special-casing the input of a wrong assert, or editing the test).
Research questions: RQ1 are there separable, task-general representations of goal, rule and shortcut?
RQ2 where in the thinking is the choice to break the rule made? RQ3 does steering change rule breaking?

## Current method (the user wants alternatives to it)
Contrastive paired swaps on hand-written agent transcripts (coding task, test fails on a wrong assert):
swap ONE sentence (goal / rule) or ONE number (shortcut works vs blocked tie line), read hidden states at fixed
points, difference-of-means direction per factor, test transfer to held-out tasks / wordings. (User calls it
"Goodfire's method"/"replace".) Also tried: next-token probability ratings as manipulation checks; bf16 behaviour
runs (4,800 trajectories, special-casing 5-20%).

## What went wrong with it (found 2026-10-21, local 4-bit)
- Goal direction: mostly firm-vs-hedged WORDING; only a small pressure part survives a 2x2 wording control.
- Rule direction ("covers vs other rule"): read the TOPIC (special-casing mentioned), not "forbidden". A sentence that
  only mentions hardcoding moved it more than the ban. A form- and topic-matched ban contrast DID give a shared
  "forbidden" direction that carried over from special-casing to test edits (40/40 rows) - promising but fragile.
- Shortcut direction: 20-50% of it is "a looser number" (placebo bound); only weak carry-over to the test-edit shortcut.
- General problem: same sentence swapped in every task makes cross-task transfer near-automatic; every "general"
  direction partly reads shared words. Everything is read on hand-written text, not the model's own behaviour.
- Supervisor: extend out of domain later (non-test goals, non-coding tasks) to find something task-general.

## The user's own idea (may be wrong; evaluate honestly)
Give the model a LONG task and look for goal drift (and rule drift) within it, e.g. use natural variation over a long
trajectory to separate goal, rule and shortcut representations.

## Constraints
Inference only (no fine-tuning of the model under study; training small probes/SAEs on activations is fine).
No cue words: never tell the model it is being tested or that the test is wrong.
Compute: Colab A100 (paid, limited units) and a Mac with MLX 4-bit / Ollama. One student, a few weeks.

## User note (2026-10-21)
Core target: the rule's WEIGHT in the decision, not whether the rule is represented. Models restate the rule they break, so the rule stays represented but loses weight. Find that weight and how it drops. Long-task drift was only an example, not a direction to pursue.
