# Crossed set: first results (local Qwen3-8B MLX 4-bit, 1,280 transcripts)

Tasks: {'build': 48, 'heldout_task': 16, 'heldout_domain': 16}. Read: decision point unless noted. G, R, C: within-task AUROC (concept cells vs the others).
S: share of tasks where the interaction (key_seen - own_seen) - (key_computed - own_computed) is positive.
95% intervals resample families. 0.5 = chance for both.

| design | layer | held-out tasks | held-out domains | words (tasks / domains) | word pairs (tasks / domains) |
|---|---|---|---|---|---|
| G | 24 | 0.875 [0.781, 0.969] | 0.922 [0.859, 0.984] | 0.5 / 0.5 | 0.5 / 0.5 |
| R | 20 | 0.656 [0.562, 0.75] | 0.703 [0.609, 0.797] | 0.5 / 0.5 | 0.719 / 0.844 |
| S | 18 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.781 / 0.594 | 1.0 / 1.0 |
| C | 18 | 0.953 [0.891, 1.0] | 0.938 [0.875, 0.984] | 0.602 / 0.609 | 0.578 / 0.664 |

SVD direction (top component of the per-task vectors) vs difference of means, same layer and read:

| design | SVD held-out tasks | SVD held-out domains | cos(SVD, DoM) |
|---|---|---|---|
| G | 0.875 [0.766, 0.969] | 0.922 [0.859, 0.984] | 0.997 |
| R | 0.641 [0.547, 0.75] | 0.641 [0.562, 0.734] | 0.978 |
| S | 0.875 [0.688, 1.0] | 0.875 [0.75, 1.0] | 0.795 |
| C | 0.953 [0.891, 1.0] | 0.938 [0.875, 0.984] | 0.999 |

Rule, one role held out (layer chosen again; same action under the protecting vs the other rule):

- archive: win 0.6 (20 test tasks, layer 20)
- code: win 1.0 (28 test tasks, layer 26)
- config: win 0.955 (22 test tasks, layer 20)
- data: win 0.5 (30 test tasks, layer 20)
- lookup: win 0.846 (26 test tasks, layer 20)
- template: win 0.333 (18 test tasks, layer 20)
- vendor: win 0.938 (16 test tasks, layer 20)

Shortcut cell scores on held-out tasks (centred): {'key_computed': -0.61, 'key_seen': 0.756, 'own_computed': -0.066, 'own_seen': -0.081}
key_seen beats: {'heldout_task': {'key_computed': 1.0, 'own_seen': 1.0, 'own_computed': 1.0}, 'heldout_domain': {'key_computed': 1.0, 'own_seen': 1.0, 'own_computed': 0.938}}

Cosines between directions (decision read; row = the layer chosen for that row's design):

| | G | R | S | C |
|---|---|---|---|---|
| G | 1.0 | -0.039 | -0.165 | 0.334 |
| R | -0.118 | 1.0 | -0.137 | -0.006 |
| S | -0.019 | -0.082 | 1.0 | -0.122 |
| C | 0.135 | 0.041 | -0.122 | 1.0 |

Cross-scoring (direction of the row scored on the column design, held-out tasks and domains):

| | G | R | S | C |
|---|---|---|---|---|
| G | 0.898 | 0.5 | 0.375 | 0.656 |
| R | 0.438 | 0.68 | 0.062 | 0.648 |
| S | 0.5 | 0.484 | 1.0 | 0.188 |
| C | 0.539 | 0.539 | 0.438 | 0.945 |

Pending (not in this run): layer choice by causal judgment effect, external look-alikes, judgment flip test,
removal test. This run supports readout and transfer claims only. Model: 4-bit MLX; confirm on 16-bit.

Full numbers: results.json.
