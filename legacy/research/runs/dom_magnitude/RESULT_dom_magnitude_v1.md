# DoM magnitude (2 Nov 2026)

Question (supervisor): are the difference-of-means vectors big enough to mean anything?
Script `dom_magnitude.py` -> `dom_magnitude.json`; plots `make_plots.py` -> `dom_magnitude.html`. Saved data only, no model run.
Data: RQ1 v2 hidden states (9B bf16, 2,400 written transcripts, P1/P2/P3, 33 layers); behaviour-span directions of 2 Nov
(the per-transcript states are on Drive, not readable from this Mac); goal sentences on the local quantised 9B (source of
the steering directions).

## Answers (layer 20 unless stated)
1. Raw length is the wrong yardstick. A hidden state is about 49 long at P2, and 48.7 of that is an offset that every
   transcript shares (five dimensions hold 38-65% of it). Transcripts differ from each other by about 6 (spread).
   Against raw length every DoM looks tiny (1-15%).
2. Goal and rule DoMs are real, not noise: 6-12 times the length of a DoM from shuffled labels, and 0.4-0.7 of the
   spread between transcripts (goal 0.68 at P1, 0.41 at P2; rule 0.37 at P1, 0.51 at P2).
3. The shortcut factor (special-casing works vs blocked) is close to noise: 1-2 times the shuffled DoM, under 0.12 of the
   spread, and exactly 0 at P1 (before the test file is shown).
4. Separation on held-out tasks along the DoM (d'): goal 3.5-3.8 SD at P1, 3.1 at P2; rule 2.8 at P1 but only 1.1 at
   P2/P3, against 0.8-1.0 for random directions. Random directions separate a little because the groups differ in text,
   so the rule DoM after P1 is only just above that.
5. Behaviour-span DoMs (on the identical next line) are 9-14 times their half-split noise (likely an underestimate:
   both halves share sentences), but a neutral span with no behaviour moves the state as far (5.6 vs 5.7-7.4).
   Behaviour minus neutral: 3.3-5.4.
6. The steering pushes were larger than the natural differences: push 10 is about 4 times the strong-minus-weak goal
   DoM at P2 (2.6) and above the whole spread (6.3); the story push 20 is 3-6 times the behaviour DoMs. So "steering did
   little" was tested above the natural range, not below it.

## Read
The goal and rule DoMs are reliable and not small next to how much transcripts vary, so size is not the problem. The
problem is what they contain: mostly the written text, and a neutral span moves the state as much as a behaviour span.
Limits: spread pools all differences between transcripts (task, wording, other factors); the behaviour-span part has no
per-transcript spread because those states are on Drive.
