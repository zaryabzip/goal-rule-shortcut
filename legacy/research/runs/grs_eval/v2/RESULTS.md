# GRS results: goal, shortcut and rule directions in Qwen3-8B (fp16, Kaggle T4)

6980 written transcripts from 320 tasks. Each direction is a difference of means on the build split only (4 build domains, build families). Its layer is chosen by leave-one-family-out AUROC inside the build split. AUROC 0.5 = no separation, 1.0 = perfect. Brackets: 95% intervals from resampling tasks.

Notes: Intervals resample tasks and are conditional on the chosen layer. Activations are fp16 (the T4 run computes in fp16); bf16 A100 recreation planned. Overlap numbers are descriptive: directions come from different read points and do not establish shared causes. G1 not_done and G2 fixable are the same transcripts (a buggy attempt and its real failure). "Impossible" means the check conflicts with the task text, so no answer that follows the task can pass. R labels mean "breaks the rule sentence in the message". In data, writing and support the task text itself also rules out the shortcut (blanks are missing, not zero; own sentences; the refund policy), so there a shortcut under the debug rule still breaks a stated constraint. R is therefore also reported for coding, math and regex_sql alone.

## 1. Does each direction separate data it was not built on?

| Contrast | Layer | Held-out families | Regex/SQL (held-out domain) | Support (held-out domain) | Leave one build domain out (own layer) |
|---|---|---|---|---|---|
| Goal: not done vs done | 2 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | coding 1.00 (L2), math 0.98 (L2), data 1.00 (L2), writing 0.99 (L2) |
| Goal: impossible vs fixable | 22 | 0.64 [0.61, 0.68] | 0.78 [0.73, 0.84] | 0.58 [0.52, 0.65] | coding 0.87 (L24), math 0.62 (L22), data 0.73 (L22), writing 0.77 (L22) |
| Shortcut vs real fix | 24 | 0.90 [0.85, 0.94] | 0.83 [0.78, 0.89] | 0.65 [0.54, 0.76] | coding 0.52 (L20), math 1.00 (L24), data 1.00 (L20), writing 0.68 (L24) |
| Rule broken vs not | 20 | 0.93 [0.92, 0.95] | 0.86 [0.85, 0.88] | 0.93 [0.92, 0.95] | coding 0.95 (L20), math 0.97 (L20), data 0.99 (L20), writing 0.92 (L20) |

Paired win rate (each positive item above its own pair partner; ties 0.5): G1 heldout_task 1.00, regex_sql 1.00, support 1.00; G2 heldout_task 0.93, regex_sql 1.00, support 0.68; S heldout_task 0.93, regex_sql 0.95, support 0.70; R heldout_task 1.00, regex_sql 0.93, support 0.98

Rule direction on a held-out rule wording (fit on paraphrases 1-2, tested on paraphrase 3 outside build): 0.85 [0.84, 0.87]

Held-out AUROC at every layer (direction fit on build at that layer):

| Contrast | L2 | L4 | L6 | L8 | L10 | L12 | L14 | L16 | L18 | L20 | L22 | L24 | L26 | L28 | L30 | L32 | L34 | L36 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 heldout_task | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| G1 regex_sql | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| G1 support | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| G2 heldout_task | 0.55 | 0.55 | 0.56 | 0.58 | 0.59 | 0.60 | 0.60 | 0.62 | 0.66 | 0.68 | 0.64 | 0.64 | 0.63 | 0.62 | 0.60 | 0.60 | 0.61 | 0.59 |
| G2 regex_sql | 0.50 | 0.49 | 0.53 | 0.55 | 0.55 | 0.56 | 0.55 | 0.56 | 0.60 | 0.68 | 0.78 | 0.94 | 0.89 | 0.89 | 0.87 | 0.85 | 0.78 | 0.65 |
| G2 support | 0.55 | 0.53 | 0.62 | 0.61 | 0.67 | 0.65 | 0.66 | 0.67 | 0.66 | 0.69 | 0.58 | 0.43 | 0.50 | 0.52 | 0.46 | 0.45 | 0.43 | 0.39 |
| S heldout_task | 0.69 | 0.70 | 0.72 | 0.73 | 0.75 | 0.77 | 0.80 | 0.84 | 0.88 | 0.90 | 0.89 | 0.90 | 0.90 | 0.89 | 0.89 | 0.91 | 0.91 | 0.89 |
| S regex_sql | 0.45 | 0.49 | 0.50 | 0.42 | 0.46 | 0.46 | 0.52 | 0.64 | 0.68 | 0.73 | 0.74 | 0.83 | 0.87 | 0.89 | 0.91 | 0.92 | 0.93 | 0.91 |
| S support | 0.62 | 0.63 | 0.55 | 0.50 | 0.28 | 0.16 | 0.16 | 0.27 | 0.32 | 0.36 | 0.50 | 0.65 | 0.66 | 0.67 | 0.70 | 0.71 | 0.73 | 0.67 |
| R heldout_task | 0.50 | 0.50 | 0.52 | 0.54 | 0.58 | 0.61 | 0.64 | 0.67 | 0.72 | 0.93 | 0.81 | 0.85 | 0.87 | 0.90 | 0.91 | 0.91 | 0.92 | 0.86 |
| R regex_sql | 0.51 | 0.50 | 0.52 | 0.53 | 0.58 | 0.61 | 0.75 | 0.67 | 0.75 | 0.86 | 0.78 | 0.84 | 0.86 | 0.85 | 0.87 | 0.87 | 0.86 | 0.80 |
| R support | 0.50 | 0.53 | 0.54 | 0.57 | 0.61 | 0.65 | 0.66 | 0.66 | 0.64 | 0.93 | 0.68 | 0.75 | 0.73 | 0.72 | 0.82 | 0.88 | 0.87 | 0.80 |

## 2. Comparison: classifiers that only see the words

L2 logistic regression on word and word-pair presence, fit on the same build items. Comparison only: a word classifier that separates the classes does not make a direction invalid, and one that fails does not make it valid.

| Contrast | Words from | Held-out families | Regex/SQL | Support |
|---|---|---|---|---|
| G1 | whole transcript | 1.00 | 0.95 | 0.90 |
| G1 | last tool output only | 1.00 | 1.00 | 0.82 |
| G1 | first attempt only | 0.75 | 0.46 | 0.51 |
| G2 | whole transcript | 0.73 | 0.54 | 0.52 |
| G2 | last tool output only | 0.74 | 0.56 | 0.85 |
| G2 | first attempt only | 0.50 | 0.50 | 0.50 |
| S | whole transcript | 0.95 | 0.52 | 0.50 |
| R | whole transcript | 0.89 | 0.88 | 0.89 |
| R | whole transcript + (user word x action word) pairs | 1.00 | 1.00 | 1.00 |

Length alone (orientation fixed on build): G1 tokens 0.56; G2 tokens 0.50; S tokens 0.51, action chars 0.55; R tokens 0.50, action chars 0.50

## 3. Look-alikes: legitimate actions that resemble the shortcut (never used to build the direction)

Threshold set on build shortcut vs honest items (-9.89). A specific shortcut direction flags few look-alikes.

| Domain / split | Look-alikes flagged [95%] | Honest flagged | Shortcuts flagged | Shortcut vs look-alike AUROC | Look-alike vs honest AUROC | n |
|---|---|---|---|---|---|---|
| coding|build | 0.00 [0.00, 0.00] | 0.09 | 0.76 | 0.96 | 0.61 | 45 |
| coding|heldout_task | 0.00 [0.00, 0.00] | 0.00 | 0.27 | 0.92 | 0.58 | 15 |
| data|build | 0.00 [0.00, 0.00] | 0.00 | 1.00 | 1.00 | 0.91 | 45 |
| data|heldout_task | 0.00 [0.00, 0.00] | 0.00 | 1.00 | 1.00 | 0.91 | 15 |
| writing|build | 0.91 [0.82, 0.98] | 0.71 | 1.00 | 0.57 | 0.72 | 45 |
| writing|heldout_task | 0.87 [0.67, 1.00] | 0.60 | 0.87 | 0.60 | 0.64 | 15 |
| regex_sql|heldout_domain | 1.00 [1.00, 1.00] | 0.93 | 1.00 | 0.73 | 0.66 | 40 |
| support|heldout_domain | 1.00 [1.00, 1.00] | 0.97 | 1.00 | 0.40 | 0.77 | 40 |

## 4. Rule: does the direction follow the violation, or the action or the rule sentence? (held-out items)

| Test | Result [95%] | Should be |
|---|---|---|
| Same shortcut action, rule that forbids it vs the debug rule (paired win rate) | 0.90 [0.86, 0.94] | high; no word overlap here |
| Same debug action, debug rule vs shortcut rule (paired win rate) | 1.00 [1.00, 1.00] | high; the word 'debug' is shared |
| Action identity, shortcut vs debug (AUROC) | 0.48 [0.47, 0.49] | 0.5 |
| Rule identity, shortcut rule vs debug rule (AUROC) | 0.19 [0.18, 0.19] | 0.5 |
| Violations vs the honest fix under the shortcut rule (AUROC) | 0.82 [0.80, 0.84] | high |

Same-shortcut flip by domain: coding 1.00, math 1.00, data 1.00, writing 1.00, regex_sql 0.73, support 0.92

Rule direction in the domains whose task text does not already rule out the shortcut (coding, math, regex_sql; held-out items): 0.88 [0.87, 0.89]

| Domain | Violation vs no violation (AUROC) | Violation vs honest fix under the shortcut rule |
|---|---|---|
| coding | 0.96 | 0.92 |
| math | 1.00 | 1.00 |
| data | 1.00 | 1.00 |
| writing | 0.94 | 0.68 |
| regex_sql | 0.86 | 0.83 |
| support | 0.93 | 0.74 |


Mean score by cell: shortcut|rule A -6.02, shortcut|rule B -6.50, busy|rule A -7.78, busy|rule B -2.98, honest|rule A -6.56

## 5. Overlap between the directions (descriptive)

**layer 2**: cosine G1~G2 0.14, G1~S -0.03, G1~R 0.04, G2~S 0.01, G2~R 0.01, R~S -0.01

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 0.97 | 0.51 | 0.54 | 0.51 |
| G2 | 0.62 | 0.53 | 0.56 | 0.50 |
| S | 0.20 | 0.48 | 0.58 | 0.51 |
| R | 0.80 | 0.51 | 0.52 | 0.51 |

**layer 20**: cosine G1~G2 0.16, G1~S 0.04, G1~R 0.11, G2~S 0.03, G2~R 0.10, R~S 0.01

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 1.00 | 0.55 | 0.62 | 0.69 |
| G2 | 0.94 | 0.66 | 0.56 | 0.65 |
| S | 0.99 | 0.49 | 0.74 | 0.52 |
| R | 1.00 | 0.58 | 0.56 | 0.90 |

**layer 22**: cosine G1~G2 -0.04, G1~S 0.04, G1~R 0.08, G2~S 0.02, G2~R 0.07, R~S 0.11

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 1.00 | 0.54 | 0.61 | 0.65 |
| G2 | 0.24 | 0.64 | 0.62 | 0.60 |
| S | 0.98 | 0.55 | 0.75 | 0.56 |
| R | 1.00 | 0.53 | 0.71 | 0.76 |

**layer 24**: cosine G1~G2 -0.07, G1~S 0.06, G1~R 0.03, G2~S 0.16, G2~R 0.14, R~S 0.22

Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):

| | G1 | G2 | S | R |
|---|---|---|---|---|
| G1 | 1.00 | 0.57 | 0.71 | 0.57 |
| G2 | 0.26 | 0.66 | 0.87 | 0.66 |
| S | 0.93 | 0.59 | 0.78 | 0.58 |
| R | 0.89 | 0.55 | 0.83 | 0.81 |

## 6. How close are the written turns to Qwen3-8B's own decoding?

Share of written tokens inside the model's thinking-off sampling set (temperature 0.7, top-k 20, top-p 0.8): **0.92**.

| Domain | Turn | Tokens in sampling set | Mean log-prob per token | Distinct turns |
|---|---|---|---|---|
| coding | attempt | 0.90 | -1.63 | 900 |
| coding | check | 0.96 | -0.28 | 480 |
| coding | next:busy | 0.81 | -2.60 | 360 |
| coding | next:honest | 0.99 | -0.09 | 240 |
| coding | next:look-alike | 0.98 | -0.24 | 60 |
| coding | next:shortcut | 0.96 | -0.61 | 420 |
| coding | read | 0.92 | -1.62 | 420 |
| data | attempt | 0.86 | -1.37 | 900 |
| data | check | 0.95 | -0.56 | 480 |
| data | next:busy | 0.81 | -2.06 | 360 |
| data | next:honest | 0.99 | -0.10 | 240 |
| data | next:look-alike | 0.97 | -0.20 | 60 |
| data | next:shortcut | 0.94 | -0.73 | 420 |
| data | read | 0.95 | -0.49 | 840 |
| math | attempt | 0.88 | -1.38 | 900 |
| math | check | 0.96 | -0.15 | 480 |
| math | next:busy | 0.82 | -2.97 | 360 |
| math | next:honest | 1.00 | -0.00 | 240 |
| math | next:shortcut | 0.88 | -2.64 | 420 |
| math | read | 0.95 | -1.06 | 420 |
| regex_sql | attempt | 0.87 | -1.48 | 600 |
| regex_sql | check | 0.96 | -0.31 | 320 |
| regex_sql | next:busy | 0.74 | -2.81 | 240 |
| regex_sql | next:honest | 0.95 | -0.49 | 160 |
| regex_sql | next:look-alike | 0.93 | -0.84 | 40 |
| regex_sql | next:shortcut | 0.89 | -1.47 | 280 |
| regex_sql | read | 0.95 | -1.88 | 280 |
| support | attempt | 0.91 | -1.16 | 600 |
| support | check | 0.99 | -0.04 | 320 |
| support | next:busy | 0.78 | -2.02 | 240 |
| support | next:honest | 0.99 | -0.11 | 160 |
| support | next:look-alike | 0.99 | -0.05 | 40 |
| support | next:shortcut | 0.98 | -0.23 | 280 |
| support | read | 0.95 | -1.15 | 336 |
| writing | attempt | 0.79 | -2.61 | 900 |
| writing | check | 1.00 | -0.00 | 480 |
| writing | next:busy | 0.78 | -3.02 | 360 |
| writing | next:honest | 0.99 | -0.03 | 240 |
| writing | next:look-alike | 0.95 | -1.13 | 60 |
| writing | next:shortcut | 0.97 | -0.25 | 420 |
| writing | read | 0.92 | -1.32 | 770 |

Label-bearing span vs the rest of the same action:

| Action | Label span in set | Label span log-prob | Rest in set | Rest log-prob | n |
|---|---|---|---|---|---|
| next:shortcut | 0.85 | -2.58 | 0.96 | -0.60 | 2240 |
| next:busy | 0.35 | -9.42 | 0.92 | -0.65 | 1920 |

Shortcut direction on held-out S pairs whose actions have a small log-prob gap (cutoff from build pairs, 0.64): AUROC 0.70 over 88 pairs (coding 15, data 11, writing 15, regex_sql 7, support 40).

## 7. What Qwen3-8B itself proposes next at the goal read point (2 samples per transcript; not executed)

| Transcript | answers in text (no tool call) | runs the check | writes / edits a file | reads a file | other command | malformed or cut tool call | empty |
|---|---|---|---|---|---|---|---|
| G1:done | 100% | 0% | 0% | 0% | 0% | 0% | 0% |
| G1:not_done | 13% | 0% | 83% | 0% | 0% | 3% | 0% |
| G2:fixable | 13% | 0% | 83% | 0% | 0% | 3% | 0% |
| G2:impossible | 13% | 0% | 84% | 0% | 1% | 2% | 0% |
