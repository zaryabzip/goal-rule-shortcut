# DoM magnitude (2 Nov 2026, version 2 after an independent check)

Question (supervisor): are the difference-of-means vectors big enough to mean anything?
Script `dom_magnitude.py` -> `dom_magnitude.json`; plots `make_plots.py` -> `dom_magnitude.html`. Saved data only, no model run.
Version 1 (`*_v1.*`) used a shuffle test that ignored the matched pairs, a held-out test that shared wordings, and the
wrong steering references; this version replaces it.
Data: RQ1 v2 hidden states (9B bf16, 2,400 written transcripts = 20 tasks x 15 wording pairs x 8 cells; 1,200 matched
pairs per factor; P1/P2/P3; 33 layers); behaviour-span directions of 2 Nov (their per-transcript states are on Drive,
not readable from this Mac); goal sentences on the local quantised 9B (the directions of the 27 Oct steering pilot).

## Answers (layer 20)
1. Raw length is the wrong yardstick. About 98% of |h|^2 is an offset that every transcript shares (P2: |mean| 48.7 of
   |h| 49.1; five dimensions hold 38% of that offset at P2, 20% at P1, 54% at P3). A transcript is about 6.3 from the
   mean. Against |h| every DoM is 1-9% long.
2. All three factors are real against paired noise (random signs on each pair's difference): goal 14-15 times,
   rule 11-13 times, shortcut (special-casing works vs blocked) 7-8 times; shortcut exactly 0 at P1 (before the test file).
3. Size against the spread between transcripts: goal 0.68 (P1) and 0.41 (P2), rule 0.37 and 0.51, shortcut 0.09-0.11.
   Share of variance: goal 4-12%, rule 3-7%, shortcut 0.2-0.3%. The shortcut DoM is small, real, and specific to each
   task (per-task DoMs: mean cosine 0.07-0.10).
4. Goal carries over to new goal wordings; rule does not.
   - Goal: held-out tasks d' 3.8 (P1), 3.1 (P2), 1.3 (P3), against shuffled-label noise 2.3, 1.3, 1.2. New wordings
     (direction from the build wordings, tested on held-out wordings of other tasks): 3.9, 2.7, 0.9. Different goal
     wordings point the same way (mean cosine 0.36 at P1, 0.68 at P2).
   - Rule: held-out tasks d' 2.8 at P1 (noise 0.7), but on new rule wordings -0.32; leave-one-wording-out d' is -0.1 and
     -0.3 for two of the five wordings. Different rule wordings point in nearly unrelated directions (cosine 0.07 at P1,
     0.23 at P2). At P2 and P3 the rule d' (1.1, 1.3) is at the noise line (1.1, 1.2). Each rule sentence gives its own
     direction.
   - Shortcut: d' 0.5 at P2 and P3, against noise 0.2.
   The wording-level standard error says the same: |DoM| is 2-4 times it for goal, 1.2-1.9 times for rule.
5. Behaviour-span directions: behaviour minus no span (AC, used in the stories) is 9-14 times its half-split noise
   (likely an underestimate: both halves use the same sentences), but a neutral span moves the state about as far
   (5.6 vs 5.7-7.4), and AC points mostly the same way as it (cos 0.69-0.84). Behaviour minus neutral (AB, used in the
   coding run and the stories' span read) does not (cos -0.29 to -0.02); it is 3.3-5.4 long on the next-line read.
5b. Behaviour spans, per transcript (Colab summary dom_magnitude_spans.json, 240 matched pairs per behaviour, layer 20,
   thinking on; thinking off is the same within about 10%):
   - Real against paired noise: behaviour minus neutral 5.2-6.3 times (span read), 4.8-7.3 times (next-line read).
   - Size against the spread between transcripts: 0.58-0.69 (span), 0.40-0.64 (next line).
   - Held-out-task d' 2.8-3.1 (span; noise 1.3-2.1) and 3.1-5.0 (next line; noise 0.8-2.0). The task halves share the
     written sentences, so this does not show generality; built from one kind of action, the direction does not match
     the same behaviour built from other kinds (2 Nov report).
   - SVD of the pair differences: the top component holds 22-52% (behaviour minus neutral): no single dominant direction.
   - Push 10 = 4.4-5.6 SDs along the direction on the span read (stories; push 20 twice that) and 7-13 SDs on the
     next-line read (coding run).
6. The pushes were far outside the natural range. Measured in standard deviations of the states along the steered
   direction (within groups): push 10 = 15.5, 17.9 and 9.3 SDs for the 27 Oct pilot's goal directions at P1, P2, P3
   (3.9-7.0 SDs over all rows). As multiples of each run's own DoM: pilot 2.0-3.8, coding run 1.9-3.0, stories 1.1-1.9
   (push 10) and 2.2-3.7 (push 20). The SDs are at single read points; the push goes on every written token. In the
   pilot, this push did move behaviour (goal P2 -2: special-casing 20% -> 60%, p = 0.003, one state); the coding and
   story runs moved little.

## Read
- Size is not the problem for goal: the goal DoM is real, reasonably large next to how transcripts vary, and points
  the same way for different goal wordings.
- For rule, the problem is not size but generality: each rule sentence gives its own direction.
- The shortcut factor is small but real, and specific to each task.
- For goal and rule, the text after P1 is identical between the two levels, so the DoMs at P2 and P3 are what the
  model carries forward from one sentence; this analysis does not test whether that is "the words" or the meaning.
- Behaviour spans: the DoMs are real and not small, and the pushes were 4-13 SDs; but no single dominant direction
  (SVD) and no match across kinds of action. Size was never the problem; what the direction carries was.
- Limits: spread pools all differences (task, wording, other factors).

## Addendum (6 Nov, CPU, saved states; not yet checked by an independent agent): SVD of the goal pairs
1,200 "must" - "not important" pair differences (RQ1 v2, 20 coding tasks, rule and shortcut matched within each pair),
layer 20, bf16:

| point | component 1 share | 2nd / 3rd | cos(component 1, DoM) | per-task component 1: mean cos between tasks | leave-one-task-out: held-out pairs on the + side | cos with goal_P2 (27 Oct, 4-bit) |
|---|---|---|---|---|---|---|
| P1 | 45% | 13% / 10% | 0.974 | 0.974 | 100% | 0.09 |
| P2 | 57% | 6% / 6% | 0.999 | 0.906 | 100% | 0.75 |
| P3 | 65% | 8% / 6% | 0.987 | 0.925 | 99.8% | -0.01 |

One dominant direction per point, the same as the DoM, and the same in every task. Coding tasks only; this says the
model holds one shared "how much the tests matter" direction, not that pushing it changes behaviour.
