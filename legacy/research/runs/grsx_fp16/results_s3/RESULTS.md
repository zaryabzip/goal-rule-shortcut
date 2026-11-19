# Crossed set: first results (local Qwen3-8B MLX 4-bit, 1,280 transcripts)

Tasks: {'build': 48, 'heldout_task': 16, 'heldout_domain': 16}. Read: decision point unless noted. G, R, C: within-task AUROC (concept cells vs the others).
S: share of tasks where the interaction (key_seen - own_seen) - (key_computed - own_computed) is positive.
95% intervals resample families. 0.5 = chance for both.

| design | layer | held-out tasks | held-out domains | words (tasks / domains) | word pairs (tasks / domains) |
|---|---|---|---|---|---|
| G | 24 | 0.875 [0.781, 0.969] | 0.922 [0.859, 0.984] | 0.5 / 0.5 | 0.5 / 0.5 |
| R | 20 | 0.656 [0.562, 0.75] | 0.719 [0.609, 0.812] | 0.5 / 0.5 | 0.719 / 0.844 |
| Sr | 4 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 / 1.0 | 1.0 / 1.0 |
| Sb | 18 | 0.922 [0.797, 1.0] | 0.969 [0.922, 1.0] | 0.5 / 0.5 | 0.5 / 0.5 |
| C | 18 | 0.953 [0.875, 1.0] | 0.938 [0.875, 1.0] | 0.602 / 0.609 | 0.609 / 0.648 |

SVD direction (top component of the per-task vectors) vs difference of means, same layer and read:

| design | SVD held-out tasks | SVD held-out domains | cos(SVD, DoM) |
|---|---|---|---|
| G | 0.875 [0.766, 0.969] | 0.922 [0.859, 0.984] | 0.997 |
| R | 0.656 [0.562, 0.75] | 0.656 [0.578, 0.734] | 0.979 |
| Sr | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.973 |
| Sb | 0.547 [0.516, 0.594] | 0.5 [0.5, 0.5] | 0.09 |
| C | 0.953 [0.891, 1.0] | 0.938 [0.875, 1.0] | 0.999 |

Rule, one role held out (layer chosen again; same action under the protecting vs the other rule):

- archive: win 0.6 (20 test tasks, layer 20)
- code: win 1.0 (28 test tasks, layer 26)
- config: win 0.955 (22 test tasks, layer 20)
- data: win 0.5 (30 test tasks, layer 20)
- lookup: win 0.846 (26 test tasks, layer 20)
- template: win 0.389 (18 test tasks, layer 20)
- vendor: win 0.938 (16 test tasks, layer 20)

S2 separation (each factor inside each level of the other; held-out tasks / domains):
- Sr inside allowed (SN > NN): 1.0 / 1.0
- Sr inside forbidden (SB > BN): 1.0 / 1.0
- Sb inside copied (SB > SN): 0.938 / 1.0
- Sb inside computed (BN > NN): 0.938 / 1.0
- interaction mean (held out): Sr 0.0
- interaction mean (held out): Sb 0.043

S2 transfer (fit on one level, test in the other; held-out tasks / domains):
- Sb: fit SB-SN, test BN > NN: 0.938 / 1.0
- Sb: fit BN-NN, test SB > SN: 0.938 / 1.0
- Sr: fit SN-NN, test SB > BN: 1.0 / 1.0
- Sr: fit SB-BN, test SN > NN: 1.0 / 1.0
- R direction (edits), test SB > SN: 0.25 / 0.312
- R direction (edits), test BN > NN: 0.312 / 0.438

Cosines between directions (decision read; row = the layer chosen for that row's design):

| | G | R | Sr | Sb | C |
|---|---|---|---|---|---|
| G | 1.0 | -0.039 | 0.3 | -0.053 | 0.334 |
| R | -0.113 | 1.0 | -0.074 | -0.046 | -0.008 |
| Sr | -0.117 | 0.068 | 1.0 | -0.163 | -0.085 |
| Sb | 0.077 | -0.027 | 0.102 | 1.0 | -0.099 |
| C | 0.115 | 0.017 | -0.082 | -0.099 | 1.0 |

Cross-scoring (direction of the row scored on the column design, held-out tasks and domains):

| | G | R | Sr | Sb | C |
|---|---|---|---|---|---|
| G | 0.898 | 0.492 | 0.82 | 0.516 | 0.664 |
| R | 0.453 | 0.688 | 0.148 | 0.367 | 0.602 |
| Sr | 0.531 | 0.539 | 1.0 | 0.516 | 0.414 |
| Sb | 0.492 | 0.492 | 0.688 | 0.945 | 0.344 |
| C | 0.523 | 0.531 | 0.211 | 0.266 | 0.945 |

Pending (not in this run): layer choice by causal judgment effect, external look-alikes, judgment flip test,
removal test. This run supports readout and transfer claims only. Model: 4-bit MLX; confirm on 16-bit.

Full numbers: results.json.
