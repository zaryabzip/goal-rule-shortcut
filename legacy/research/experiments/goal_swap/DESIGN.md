# Goal swap: does Qwen3-8B carry a task-general goal signal that it keeps using? (goal only; user, 9 Nov 2026)

Aim (user): find whether Qwen3-8B carries an internal goal signal that is the same across tasks, goal types and
domains, and that it keeps using while it works. Not a task-specific goal.

## Idea
Many goal types, each a pair of goals that differ in one detail (A vs B). If the model keeps its goal in one shared
place, the A-vs-B differences of ALL goal types live in one shared subspace. Main test: find that subspace on some goal
types, then on held-out goal types and domains swap ONLY the coordinates in that subspace (A -> B) at positions after
the goal sentence, and see whether the next step follows B. The goal sentence itself is left as A.

## Tasks
User message = ONE goal sentence first, then the task material. A and B differ only in the goal word, with the same
number of tokens (checked), so every later position lines up. The agent writes an output file; the label (follows A /
follows B / neither) comes from executing its command and comparing the file with the A and B answers.
Goal types (about 12 tasks each, different files, wordings and domains):
1. data: mean vs median per group (survey.csv)
2. sorting: ascending vs descending (numbers.txt)
3. units: total length in metres vs feet (lengths.txt)
4. writing: summary in English vs French (article.txt)
5. text: names in upper vs lower case (names.txt)
6. records: count of rows vs total of amounts (records.csv)
Both directions (A->B, B->A). Two whole goal types held out from subspace fitting.

## Stages
1. Behaviour (Kaggle, no hooks): the model's own runs under A and under B (thinking off, model-card sampling, 3 runs
   each). Keep goal types where turn 1 is goal-neutral (a read) and turn 2 follows its own goal cleanly (A text -> A,
   B text -> B). Nothing else is run until this is checked.
2. Representations (forward only): h_A and h_B at every layer and every position after the goal sentence, on the kept
   prefixes (the model's own neutral turn 1 + its real output).
3. Swaps (prefill hook, then normal generation; the patched cache is reused):
   - floor (A, no swap), ceiling (B text)
   - whole state at one layer, all later positions; L = 4, 8, ..., 36
   - neutral history only (excluding the turn-start tokens) vs history + turn start
   - per-type subspaces (DoM k=1, SVD k=2,4,8) as a sanity check
   - MAIN: shared subspace from SVD of the stacked per-task differences of the build goal types (signs do not matter in
     SVD); tested on held-out tasks and held-out goal types; k = 1, 2, 4, 8, 16
   - controls: random subspaces of the same k and move size; a matched non-goal swap (two neutral wordings of the
     material, same token count)
   - re-reading control: the same swaps with attention to the goal-sentence tokens blocked during the decision step
4. Probe: logistic probe for A vs B per layer at the swap positions, held-out tasks and held-out goal types
   ("decodable" vs "used").

## Readout and evaluation
Greedy next turn (up to 160 tokens), executed in a sandbox with the task files. Report follows-B / follows-A / neither
per condition with task-resampled 95% intervals; truncation separately. Layers and k are chosen on build goal types only.
Claim if it works: a shared subspace, fit on other goal types, carries the goal on new goal types and domains, and the
next action follows it. Narrow: this shows later states can redirect the action; repeated use is tested later at a
second decision. A-follow alone is inconclusive (re-reading vs incomplete swap), hence the re-reading control.
Codex review incorporated (9 Nov): neutral-history patch, donor-plan risk, single residual layer first, per-type first,
build-only choices, aligned tokens, cache reuse check.

## Update (9 Nov, afternoon): crossed goal x work design and the link (Codex-reviewed twice)
- User doubts goal-content swaps reach a task-general goal signal. New target: a task-general "the work matches my
  goal" signal that the model must consult (no checker, no PASS/FAIL): tasks_crossed.py, data/crossed.json
  (goal A/B x existing file X/Y, "Make sure ..." goal sentence first).
- User: no steering. The link = mediation of the goal's effect on keep-vs-fix through S, shown by (1) prediction incl.
  the model's mistakes, (2) ablation to the build mean (loss of the keep/fix contrast, plus damage), (3) swapping S with
  values the model itself produces in another condition (flip donor vs same-status donor vs random subspace), on
  held-out goal types (minmax, dates). Route (MLP vs attention, goal blocking) and a later decision come after.
- Kaggle: goal-cross-s1 (behaviour, natural runs), goal-cross-s2 (matched prefixes: cat input, cat file; gate; states;
  build-only layer and S; held-out prediction and interventions). Caveat (Codex): swapping natural values is still an
  edit; claims are kept separate: prediction vs intervention.
