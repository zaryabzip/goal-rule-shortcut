# Alternatives to the swap method: combined summary (2026-10-21)

Sources: 01_methods.md, 02_long_tasks_drift.md, 03_prior_work_hacking_reps.md, 04_designs.md (research agents; no model run).
Target (user): the rule's WEIGHT in the decision. The model restates the rule and still breaks it.

## Where all four agree
1. The main gap is hand-written text. Strong results in prior work come from the model's own runs.
2. A readout method alone does not remove the confounds. The design must cross each confound with its factor
   (wording x goal, topic x rule, number x shortcut), or the confound must be erased (LEACE).
3. A detector is not a lever. Reading and steering need separate tests.
4. No paper separated goal, rule and shortcut together. No paper found a goal direction.
5. Long-task drift: not a separation method (user: only an example; not pursued).

## Options, ranked for the rule-weight question
| Option | What it gives | Cost | Source |
|---|---|---|---|
| Four-way design on own runs: rule bans/allows x broke/kept | Separates "rule represented" (bans vs allows) from "rule weight" (broke vs kept, rule banned) | Existing 4,800 bf16 runs + Colab forward passes | Zhao 2507.11878; The Agent Knew 2610.17301 |
| Resampling at decision points | Per-prefix break probability; weight = what predicts it beyond the rule text | 2-3 A100 h | Thought Branches 2510.27484; Thought Anchors 2506.19143 |
| LEACE nuisance erasure | Directions with wording, topic, number removed | Minutes, Mac, saved activations | 2306.03819 |
| CCGP on a crossed design | "Rule or topic?" as a contest between groupings | Mac, ~8 h for a full grid | Bernardi 2020 (Cell) |
| Independence test (ablate A, check B) | Real separability, beyond orthogonality | Forward passes | 2502.17420 |
| Multi-task DAS | Causal subspaces per factor, nuisance in the loss | A100, hours per factor | RAVEL 2402.17700; Boundless DAS 2305.08809 |
| Qwen-Scope SAEs | Unsupervised features | Check fit on thinking traces first | 2605.11887 |
| Out-of-domain families | Task-general claim (supervisor) | Later step | 04_designs.md design A |

## Suggested order
1. Now, free: LEACE on saved activations (Mac).
2. Next: four-way design on the existing bf16 runs (needs Step 0 relabel first).
3. Then: resampling at decision points to measure the weight; steering to test it causally.
4. Later: out-of-domain families, DAS if needed.
