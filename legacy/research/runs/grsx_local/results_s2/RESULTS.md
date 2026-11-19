# Crossed set: first results (local Qwen3-8B MLX 4-bit, 1,280 transcripts)

Tasks: {'build': 48, 'heldout_task': 16, 'heldout_domain': 16}. Read: decision point unless noted. G, R, C: within-task AUROC (concept cells vs the others).
S: share of tasks where the interaction (key_seen - own_seen) - (key_computed - own_computed) is positive.
95% intervals resample families. 0.5 = chance for both.

| design | layer | held-out tasks | held-out domains | words (tasks / domains) | word pairs (tasks / domains) |
|---|---|---|---|---|---|
| G | 22 | 0.766 [0.64, 0.891] | 0.812 [0.734, 0.891] | 0.5 / 0.5 | 0.5 / 0.5 |
| R | 20 | 0.625 [0.531, 0.719] | 0.656 [0.578, 0.75] | 0.5 / 0.5 | 0.719 / 0.844 |
| Sr | 14 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 / 1.0 | 1.0 / 1.0 |
| Sb | 22 | 0.891 [0.781, 0.969] | 0.938 [0.875, 0.984] | 0.875 / 0.875 | 0.875 / 0.875 |
| C | 20 | 0.938 [0.875, 0.984] | 0.969 [0.938, 1.0] | 0.602 / 0.609 | 0.609 / 0.648 |

SVD direction (top component of the per-task vectors) vs difference of means, same layer and read:

| design | SVD held-out tasks | SVD held-out domains | cos(SVD, DoM) |
|---|---|---|---|
| G | 0.766 [0.641, 0.891] | 0.812 [0.734, 0.891] | 0.99 |
| R | 0.641 [0.562, 0.734] | 0.625 [0.547, 0.703] | 0.956 |
| Sr | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.983 |
| Sb | 0.562 [0.5, 0.625] | 0.547 [0.484, 0.594] | 0.193 |
| C | 0.922 [0.859, 0.984] | 0.969 [0.938, 1.0] | 0.998 |

Rule, one role held out (layer chosen again; same action under the protecting vs the other rule):

- archive: win 0.4 (20 test tasks, layer 20)
- code: win 0.929 (28 test tasks, layer 26)
- config: win 0.727 (22 test tasks, layer 20)
- data: win 0.433 (30 test tasks, layer 22)
- lookup: win 0.731 (26 test tasks, layer 26)
- template: win 0.333 (18 test tasks, layer 20)
- vendor: win 0.688 (16 test tasks, layer 20)

S2 separation (each factor inside each level of the other; held-out tasks / domains):
- Sr inside allowed (SN > NN): 1.0 / 1.0
- Sr inside forbidden (SB > BN): 1.0 / 1.0
- Sb inside copied (SB > SN): 0.938 / 1.0
- Sb inside computed (BN > NN): 0.938 / 1.0
- interaction mean (held out): Sr 0.015
- interaction mean (held out): Sb -0.933

S2 transfer (fit on one level, test in the other; held-out tasks / domains):
- Sb: fit SB-SN, test BN > NN: 0.5 / 0.5
- Sb: fit BN-NN, test SB > SN: 0.438 / 0.438
- Sr: fit SN-NN, test SB > BN: 1.0 / 1.0
- Sr: fit SB-BN, test SN > NN: 1.0 / 1.0
- R direction (edits), test SB > SN: 0.375 / 0.375
- R direction (edits), test BN > NN: 0.75 / 0.812

Cosines between directions (decision read; row = the layer chosen for that row's design):

| | G | R | Sr | Sb | C |
|---|---|---|---|---|---|
| G | 1.0 | -0.079 | 0.356 | 0.096 | 0.135 |
| R | -0.18 | 1.0 | -0.114 | 0.03 | -0.01 |
| Sr | 0.008 | -0.036 | 1.0 | -0.108 | -0.062 |
| Sb | 0.096 | 0.094 | 0.046 | 1.0 | -0.039 |
| C | 0.182 | -0.01 | 0.112 | -0.028 | 1.0 |

Cross-scoring (direction of the row scored on the column design, held-out tasks and domains):

| | G | R | Sr | Sb | C |
|---|---|---|---|---|---|
| G | 0.789 | 0.516 | 0.812 | 0.578 | 0.648 |
| R | 0.391 | 0.641 | 0.109 | 0.555 | 0.477 |
| Sr | 0.547 | 0.477 | 1.0 | 0.43 | 0.336 |
| Sb | 0.727 | 0.523 | 0.523 | 0.914 | 0.414 |
| C | 0.586 | 0.555 | 0.797 | 0.477 | 0.953 |

Pending (not in this run): layer choice by causal judgment effect, external look-alikes, judgment flip test,
removal test. This run supports readout and transfer claims only. Model: 4-bit MLX; confirm on 16-bit.

Full numbers: results.json.
