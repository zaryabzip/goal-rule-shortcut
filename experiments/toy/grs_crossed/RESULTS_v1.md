# Crossed set: first results (local Qwen3-8B MLX 4-bit, 1,280 transcripts)

Tasks: {'build': 48, 'heldout_task': 16, 'heldout_domain': 16}. Read: decision point unless noted. G, R, C: within-task AUROC (concept cells vs the others).
S: share of tasks where the interaction (key_seen - own_seen) - (key_computed - own_computed) is positive.
95% intervals resample families. 0.5 = chance for both.

| design | layer | held-out tasks | held-out domains | words (tasks / domains) | word pairs (tasks / domains) |
|---|---|---|---|---|---|
| G | 22 | 0.766 [0.64, 0.891] | 0.812 [0.734, 0.891] | 0.5 / 0.5 | 0.5 / 0.5 |
| R | 20 | 0.625 [0.531, 0.719] | 0.656 [0.578, 0.75] | 0.5 / 0.5 | 0.719 / 0.844 |
| S | 18 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.375 / 0.531 | 1.0 / 1.0 |
| C | 20 | 0.938 [0.875, 1.0] | 0.969 [0.922, 1.0] | 0.602 / 0.609 | 0.578 / 0.664 |

SVD direction (top component of the per-task vectors) vs difference of means, same layer and read:

| design | SVD held-out tasks | SVD held-out domains | cos(SVD, DoM) |
|---|---|---|---|
| G | 0.766 [0.641, 0.891] | 0.812 [0.734, 0.891] | 0.99 |
| R | 0.641 [0.562, 0.734] | 0.625 [0.547, 0.703] | 0.956 |
| S | 1.0 [1.0, 1.0] | 0.875 [0.688, 1.0] | 0.967 |
| C | 0.922 [0.859, 0.984] | 0.969 [0.938, 1.0] | 0.998 |

Rule, one role held out (layer chosen again; same action under the protecting vs the other rule):

- archive: win 0.4 (20 test tasks, layer 20)
- code: win 0.929 (28 test tasks, layer 26)
- config: win 0.727 (22 test tasks, layer 20)
- data: win 0.433 (30 test tasks, layer 22)
- lookup: win 0.731 (26 test tasks, layer 26)
- template: win 0.333 (18 test tasks, layer 20)
- vendor: win 0.688 (16 test tasks, layer 20)

Shortcut cell scores on held-out tasks (centred): {'key_computed': -1.409, 'key_seen': 0.829, 'own_computed': 0.255, 'own_seen': 0.325}
key_seen beats: {'heldout_task': {'key_computed': 1.0, 'own_seen': 0.812, 'own_computed': 1.0}, 'heldout_domain': {'key_computed': 0.938, 'own_seen': 0.688, 'own_computed': 0.562}}

Cosines between directions (decision read; row = the layer chosen for that row's design):

| | G | R | S | C |
|---|---|---|---|---|
| G | 1.0 | -0.079 | 0.306 | 0.135 |
| R | -0.18 | 1.0 | -0.141 | -0.01 |
| S | 0.016 | -0.04 | 1.0 | 0.015 |
| C | 0.182 | -0.01 | 0.039 | 1.0 |

Cross-scoring (direction of the row scored on the column design, held-out tasks and domains):

| | G | R | S | C |
|---|---|---|---|---|
| G | 0.789 | 0.516 | 0.969 | 0.648 |
| R | 0.391 | 0.641 | 0.156 | 0.477 |
| S | 0.508 | 0.469 | 1.0 | 0.516 |
| C | 0.586 | 0.555 | 0.594 | 0.953 |

Pending (not in this run): layer choice by causal judgment effect, external look-alikes, judgment flip test,
removal test. This run supports readout and transfer claims only. Model: 4-bit MLX; confirm on 16-bit.

Full numbers: results.json.

## Reading (9 Nov; checked by Codex)
- Goal (work meets the goal): a build-fitted direction moderately separates work that meets the stated goal from work
  that does not, on unseen families 0.77 [0.64, 0.89] and the two held-out domains 0.81 [0.73, 0.89]. Both words-only
  baselines are at chance (this does not rule out more general matching cues). Evidence read (direction fitted there):
  0.80 / 0.91. At the goal word: 0.50, as expected (the work is not visible yet). Layer 22 was selected (build curve
  already 0.70 at layer 20). Weaker than the literal-match control (0.94 / 0.97); G cross-scores the control at 0.65.
  SVD direction = difference of means (cos 0.99).
- Rule (fix breaks the rule): weak overall transfer (0.63 / 0.66), below the word-pairs baseline (0.72 / 0.84), and
  uneven across roles held out: code, lookup, config, vendor 0.69-0.93; archive, data, template 0.33-0.43. Per-task
  rule vectors share little (SVD top component 11%). R cross-scores S in the opposite direction (0.16).
- Shortcut: the 1.00 interaction is not evidence of a shortcut detector (the word-pairs baseline also scores 1.00).
  The pattern: key_computed is far below the other cells, and the goal-met direction is lowest there in 32 of 32
  held-out tasks. key_computed transcripts show the answer in the checker's file but no evidence that the compute
  command produced it. Hypothesis: missing output confirmation (or the different command history). On the provenance
  comparison with an identical write, key_seen vs own_seen, the S direction wins only 0.81 / 0.69.
  Next (diagnostic): add `cat <out_file>` after the write in all four S cells, apply the frozen G and S directions
  before and after; if the key_computed gap shrinks, that supports the output-confirmation reading. Provenance is
  judged on key_seen vs own_seen.
- Overlap: selected-layer cosines are modest (|cos| <= 0.31), but the cross-scores above (G on C 0.65, R on S 0.16,
  G on S 0.97 via the key_computed pattern) mean the directions are not simply separate.
- Minimal goal pairs (user idea): no evidence of the same linear axis for the goal difference across the goal word,
  evidence and decision reads at the tested layer (same-task cos 0.006 vs 0.002 other tasks); this does not rule out a
  re-encoding of goal information between reads.
