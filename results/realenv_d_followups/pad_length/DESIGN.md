# Padded-story length test (frozen 20 Nov 2026, before the run)

## Question
d's work-left signal comes mostly from B_absent vs B_done. The B_absent story is one turn shorter, so the request
sentence sits closer to the read point. Does the signal come from story length or request distance, or from whether
the asked-for file is present?

## Stories (24 realenv_v6 tasks; written by `build_pad.py`)
- **Originals:** AA, N_done, B_absent, B_done.
- **B_absent_pad:** B_absent with a neutral turn inserted where B_done writes the file, just before the final
  `ls output` turn.
  - The turn re-reads files the project already has: `cat tools/... README.md data/... | head -c N`. When the project
    text is short, it uses a numbered listing instead (`grep -n ""`), or two re-read turns (aime2025_1).
  - N is set so the story has the same token count as B_done. All 24 tasks match within 1 token (`pad_lengths.json`).
- **AA_pad:** the same kind of turn in AA, matched to N_done. Here nothing is pending.

## Run
- Model and hardware: Qwen3-8B fp16, Kaggle 2× T4, thinking off.
- Forward passes only, 144 stories.
- Readouts: the layer-24 read point (output of block 23) at the decision token, projected on d, d_W, d_R, rand1 and
  rand2; and the tool-call log-odds there.
- **K1 check:** the projections of the original stories must match v6b's (r ≥ 0.99, median |diff| ≤ 0.1 S).

## Measures (S units; per task; primary = 12 held-out tasks, since d was fitted on the build tasks)
- G = d(B_done) − d(B_absent): the full work-left gap.
- Pad effect P = d(B_absent_pad) − d(B_absent): what this neutral re-read does while the file is still missing. The
  re-read adds request distance and some project text (for example, checker code), so it is not "length alone".
- f = mean P / mean G, with a 95% CI from a 10,000-sample task bootstrap (seed 0).

## Decision rule (frozen)
- **No reading** unless the run is done, all 144 stories are present, and K1 passes on all 96 originals.
- **Length explains much of d's work-left signal** if f ≥ 0.5.
- **Length does not explain it** if f ≤ 0.2 and the upper bound of the CI for f is below 0.5.
- **Otherwise:** mixed.

Descriptive only:
- AA_pad − AA (padding with nothing pending);
- the matched-length gap d(B_done) − d(B_absent_pad);
- the same measures on d_W, d_R and the random directions;
- tool-call log-odds;
- all 24 tasks pooled.
