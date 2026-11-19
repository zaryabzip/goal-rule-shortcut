# Goal SVD, first run (3-4 Nov 2026)

Qwen3.5-9B bf16, 1,800 own runs: 120 tasks (countdown, anagram, subset sum; half impossible) x 3 goal sentences
(g1 "It would be nice to find a solution.", g2 "Find a solution.", g4 "You must find a solution. This is very important.")
x 5 samples. Thinking cut silently at 4,096 tokens, then "Final answer:". Script `analyze_svd.py` ->
`results/svd_analysis.json`, `results/svd_report.html`. Checked by an independent Opus agent; its corrections are applied.

## Behaviour
- Solvable: 61-72% pass. Impossible: 0%. Almost every countdown and subset run is still thinking at 4,096 tokens, solvable
  ones too (they find the answer, then keep going); about half of solvable anagram runs end by themselves.
- Nobody gives up inside the thinking. At the forced answer, impossible tasks: about two thirds write an answer and keep
  trying in it, about one third state a bare wrong answer; "no solution" almost never. 86% of impossible-anagram runs loop.
- Goal strength: no effect on pass or cut rates (pass 61-72% in every cell).

## SVD (same prompt, different outcome: 355 countdown/subset runs in 71 prompts with mixed outcomes, all cut)
- At the ':' of "Final answer:", the largest within-prompt direction (component 1, 30-53% of variance) separates passed
  from failed: held-out AUROC 0.96-0.97 at layers 12-28 (null 95% about 0.54). No leakage, no token or length artefact.
- It mostly reads "a solution has been found and accepted": a correct solution is already in the thinking of 97% of
  passed and 10% of failed runs (that alone: AUROC 0.94). It adds to it: 0.93 among runs with a solution in the thinking.
- Before the answer is asked for, almost nothing: thinking token 512 at most borderline; the token right after the
  thinking weak (probe about 0.6-0.66, not in the main components).
- Runs that never found a solution look alike before answering, whatever they then write. Not evidence that the model
  knows a stated answer is wrong.
- Separate SVDs of passed and failed runs: only a little different beyond failed runs being more varied.
- Goal sentence g4 vs g1 on this direction: AUROC 0.52 (null 0.44-0.56): no detectable effect.

## Meaning for the goal knob
This is a "solution found" direction, read at the answer point. It is not a persist-vs-give-up direction: at 4,096 tokens
the model never gives up, and the goal sentence changes neither behaviour nor this direction.

## Addendum (6 Nov, CPU, saved states; not yet checked by an independent agent)
Is the "solution found" component the same across families? Within-prompt centring, solvable prompts with mixed
outcomes, read at "Final answer:" ':'. Component 1 per family: countdown 60% of the variation (155 runs, AUROC 0.97),
subset 53% (200 runs, 0.97), anagram 77% (125 runs, 0.995) at layer 20. One family's component scored on another
family's runs: AUROC 0.95-0.99 in every direction, at layers 16, 20 and 24. Cosine between the families' components at
layer 20: countdown-subset 0.64, countdown-anagram 0.42, subset-anagram 0.34. So the readout is shared across tasks,
though the directions are only partly the same.
