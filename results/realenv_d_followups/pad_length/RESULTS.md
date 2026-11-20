# Padded-story length test: results (20 Nov 2026; Kaggle `skipidypop/grs-pad-length`)

## In one line
Padding a "file still missing" story to the length of its "file done" version (within 1 token) moves d only 17% of the
way to "done". At that length, 83% of the gap remains. Story length does not explain d's work-left signal (frozen verdict).

## Run
- **Stories and readouts:** 24 tasks × 6 stories, forward passes only. Qwen3-8B fp16 on 2× T4, thinking off; layer
  24 at the decision token.
- **Checks:** K1 passed (r = 0.9999 with v6b on all 96 original stories). All 144 stories are complete.
- **Padding:** a neutral turn that re-reads project files, matched to the done story within 1 token
  (`pad_lengths.json`). It matches exactly in 21 of 24 tasks; the other 3 (c292, d_bike, aime2025_17) are 1 token
  longer. On the 10 exactly matched held-out tasks: f = 0.19, gap left +2.44 S.

## Results (held-out 12 tasks, S units)

| | Value |
|---|---|
| Full gap, absent → done (G) | +3.05 |
| Padding only, file still missing (P) | +0.52 |
| Share of the gap from padding (f = P/G) | **0.17**, 95% CI [0.12, 0.22] |
| Gap left at equal length (done − padded absent) | +2.54 |
| Same padding with nothing pending (AA_pad − AA) | −0.48 |

- The frozen rule (f ≤ 0.2 and CI upper < 0.5) gives **"length does not explain"**. All 24 tasks pooled: f = 0.16
  [0.13, 0.20].
- **Per task:** in every held-out task the padded story stays much closer to "absent" than to "done" (`analysis/results.txt`).
- **The padding is not a pure length effect.** It raised d slightly in the absent stories (+0.52) but lowered it when
  nothing was pending (−0.48). The re-read text itself (for example, checker code) may matter. Either way it is small
  next to the gap.
- **d's parts:** d_R f = 0.20, d_W f = 0.11. The random directions barely move (gaps of 0.19 and 0.04 S).
- **Behaviour:** tool-call log-odds for absent +5.1, padded absent +1.5, done −20.4. On average, the padded model still
  leans toward a tool call while the file is missing; 4 of 12 tasks lean the other way. These are next-token logits,
  not generated runs.

## What it means
Making the story as long as the done version, with the request just as far away, reproduces only a small part of d's
work-left signal. So length and request distance are not what drive it; whether the asked-for file is there remains the
best explanation. This test pads with one kind of re-read turn, so it does not fully pin down the role of the turn's
content. Even so, the length gap that was flagged does not undo d.
