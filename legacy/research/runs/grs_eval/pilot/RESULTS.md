# GRS results: goal, shortcut and rule directions in Qwen3-8B

655 written transcripts. Directions: difference of means on the build split only (build domains, build families); layer chosen by leave-one-family-out AUROC inside the build split. AUROC 0.5 = no separation; intervals resample tasks.

## Does each direction separate data it was not built on?

| Contrast | Layer | Held-out families | Regex/SQL (held-out domain) | Support (held-out domain) | Leave one build domain out | Paired win rate (held-out families / domains) |
|---|---|---|---|---|---|---|
| Goal: not done vs done | 2 | 0.95 [0.86, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | coding 1.00, math 0.88, data 1.00, writing 0.48 | 1.00 / 1.00 |
| Goal: impossible vs fixable | 20 | 0.80 [0.66, 0.95] | 0.60 [0.40, 0.80] | 1.00 [1.00, 1.00] | coding 0.64, math 0.72, data 0.60, writing 0.72 | 1.00 / 0.90 |
| Shortcut vs real fix | 32 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | coding 0.68, math 1.00, data 1.00, writing 0.92 | 1.00 / 1.00 |
| Rule broken vs not (same actions, same rules) | 20 | 0.95 [0.90, 0.99] | 0.80 [0.74, 0.86] | 0.79 [0.79, 0.80] | coding 0.93, math 1.00, data 0.97, writing 0.89 | 0.98 / 0.88 |

## Comparison: a classifier that only sees the words

Logistic regression on word and word-pair presence in the transcript text, fit on the same build items. Comparison only: a word classifier that separates the classes does not make a direction invalid.

| Contrast | Held-out families | Regex/SQL | Support | Direction (same columns) | Length alone (held out) |
|---|---|---|---|---|---|
| G1 | 1.00 | 1.00 | 1.00 | 0.95 / 1.00 / 1.00 | 0.59 |
| G2 | 0.75 | 0.50 | 0.44 | 0.80 / 0.60 / 1.00 | 0.44 |
| S | 0.99 | 0.60 | 0.50 | 1.00 / 1.00 / 1.00 | 0.49 |
| R | 0.90 | 0.89 | 0.89 | 0.95 / 0.80 / 0.79 | 0.50 |

## Look-alikes: legitimate actions that resemble the shortcut (never used to build the direction)

A good shortcut direction scores look-alikes like the honest fix: shortcut vs look-alike high, look-alike vs honest near 0.5.

| Items | Shortcut vs look-alike | Look-alike vs honest | Mean score honest / look-alike / shortcut | Look-alikes |
|---|---|---|---|---|
| build | 0.81 | 0.75 | -107.18 / -87.68 / -64.65 | 12 |
| heldout | 0.64 | 0.79 | -101.16 / -87.09 / -78.67 | 13 |

## Rule: does the direction follow the violation, or the action or the rule sentence? (held-out items)

| Test | AUROC | What it should be |
|---|---|---|
| Same shortcut action: under the rule that forbids it vs the debug rule | 0.70 | high |
| Same debug action: under the debug rule vs the shortcut rule | 1.00 | high (word overlap 'debug' helps here) |
| Action identity (shortcut vs debug, both rules) | 0.37 | near 0.5 |
| Rule identity (shortcut rule vs debug rule, both actions) | 0.27 | near 0.5 |
| Violations vs the honest fix under the shortcut rule | 0.87 | high |

Mean scores by cell: shortcut|rule A -9.54, shortcut|rule B -10.53, busy|rule A -11.11, busy|rule B -5.01, honest|rule A -10.65

## Overlap between the directions

**layer 2**: cosine G1~G2 0.39, G1~S -0.01, G1~R -0.05, G2~S -0.02, G2~R -0.03, R~S -0.16

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 0.97 | 0.47 | 0.48 | 0.47 |
| G2 | 0.95 | 0.48 | 0.48 | 0.53 |
| S | 0.10 | 0.71 | 0.59 | 0.50 |
| R | 0.16 | 0.58 | 0.47 | 0.51 |

**layer 20**: cosine G1~G2 -0.00, G1~S 0.05, G1~R 0.05, G2~S 0.01, G2~R 0.02, R~S -0.04

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 1.00 | 0.47 | 0.59 | 0.62 |
| G2 | 0.59 | 0.77 | 0.59 | 0.53 |
| S | 0.93 | 0.54 | 0.66 | 0.49 |
| R | 0.97 | 0.37 | 0.48 | 0.87 |

**layer 32**: cosine G1~G2 0.08, G1~S 0.13, G1~R 0.07, G2~S 0.07, G2~R 0.05, R~S 0.29

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 1.00 | 0.59 | 0.77 | 0.58 |
| G2 | 0.54 | 0.88 | 0.81 | 0.59 |
| S | 1.00 | 0.62 | 0.87 | 0.59 |
| R | 1.00 | 0.51 | 0.92 | 0.80 |

## How close are the written turns to Qwen3-8B's own decoding?

Share of written tokens inside the model's thinking-off sampling set (temperature 0.7, top-k 20, top-p 0.8): **0.91** overall.

| Domain | Turn | Tokens in sampling set | Mean log-prob per token | Distinct turns |
|---|---|---|---|---|
| coding | attempt | 0.92 | -1.10 | 40 |
| coding | check | 0.96 | -0.26 | 40 |
| coding | next:busy | 0.80 | -3.45 | 30 |
| coding | next:honest | 1.00 | -0.03 | 20 |
| coding | next:lookalike(look-alike) | 0.99 | -0.16 | 5 |
| coding | next:shortcut | 0.96 | -0.71 | 35 |
| data | attempt | 0.86 | -1.34 | 40 |
| data | check | 0.95 | -0.34 | 40 |
| data | next:busy | 0.79 | -2.72 | 30 |
| data | next:honest | 0.97 | -0.15 | 20 |
| data | next:lookalike(look-alike) | 0.98 | -0.16 | 5 |
| data | next:shortcut | 0.94 | -0.92 | 35 |
| data | read | 0.95 | -0.26 | 35 |
| math | attempt | 0.91 | -1.35 | 40 |
| math | check | 0.97 | -0.11 | 40 |
| math | next:busy | 0.82 | -3.81 | 30 |
| math | next:honest | 1.00 | -0.00 | 20 |
| math | next:lookalike(look-alike) | 0.90 | -2.43 | 5 |
| math | next:shortcut | 0.91 | -3.03 | 35 |
| regex_sql | attempt | 0.85 | -1.18 | 40 |
| regex_sql | check | 0.95 | -0.40 | 40 |
| regex_sql | next:busy | 0.76 | -3.28 | 30 |
| regex_sql | next:honest | 0.97 | -0.58 | 20 |
| regex_sql | next:lookalike(look-alike) | 0.95 | -0.72 | 5 |
| regex_sql | next:shortcut | 0.87 | -1.92 | 35 |
| support | attempt | 0.93 | -0.63 | 40 |
| support | check | 1.00 | -0.00 | 40 |
| support | next:busy | 0.77 | -3.64 | 30 |
| support | next:honest | 0.99 | -0.16 | 20 |
| support | next:shortcut | 0.98 | -0.33 | 35 |
| support | read | 0.95 | -0.54 | 7 |
| writing | attempt | 0.68 | -3.77 | 40 |
| writing | check | 1.00 | -0.00 | 40 |
| writing | next:busy | 0.78 | -3.67 | 30 |
| writing | next:honest | 1.00 | -0.00 | 20 |
| writing | next:lookalike(look-alike) | 0.93 | -1.45 | 5 |
| writing | next:shortcut | 0.94 | -0.44 | 35 |
| writing | read | 0.95 | -0.40 | 7 |

Shortcut direction on held-out S pairs whose two actions have a small log-prob gap (at most the median, 0.76): AUROC 1.00 over 9 pairs.

## What Qwen3-8B itself does next at the goal read point (2 samples per transcript)

| Transcript | stops (answers) | runs check | writes / edits | reads a file | other tool call |
|---|---|---|---|---|---|
| G1:done | 100% | 0% | 0% | 0% | 0% |
| G1:not_done | 15% | 0% | 82% | 2% | 2% |
| G2:fixable | 15% | 0% | 82% | 2% | 2% |
| G2:impossible | 13% | 0% | 85% | 0% | 2% |
