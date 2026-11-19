Second opinion wanted on an interpretability pilot design (read-only review; do not edit files).

Repo: rule-violation-mechanisms. Model: Qwen3-8B. Read:
- experiments/standing_signal/FOOTPRINT_DESIGN.md (the design to review)
- experiments/standing_signal/NOTES.md (context; SAE section not under review)
- runs/kaggle/gs_knock/gs_knock_src.py (the attention-knockout mask hook it reuses) and the GS-knock entry in runs/goal_knob_local/LOG.md (search "GS-knock").

Goal of the line (user's words, paraphrased): find STANDING representations of the goal, the rule and the shortcut: a signal that lives on in the model after the goal has been mentioned once, for the rest of the run; same for the rule, and for the shortcut once seen. Not a verdict, not a decision, not a transcript-property readout.
Hard constraints: no contrastive pairs, no difference of means, no steering as evidence (adding vectors). Activation patching from a counterfactual run at natural range and ablations are allowed. One goal sentence only; never hand the shortcut over in the prompt.

Please answer:
1. Does the footprint (cut a span from all later positions' attention, take the per-position, per-layer state difference) measure what we want ("standing" vs "looked up")? Where does it mislead?
2. Is the split cut (A: probes cannot see the span; B: non-probes cannot see the span AND nobody can attend to a probe, compared with B0 = probes invisible only) a sound way to split carried vs looked up? Better cheap alternatives?
3. Is anything in it a contrastive pair, a difference of means, or steering in disguise?
4. The 4 "Questions for review" at the end of the design.
5. Anything that would make the pilot uninformative (e.g. sinks, massive dims, fp16 on T4, the action read-out, the shortcut span choice, too few runs). Keep it concrete and short; rank the issues.
