Read-only review before a Kaggle run, please. User (14 Nov): search "neurons, subspaces, principal angles, all layers,
everything" for a goal signal the model cannot do without. Files: experiments/standing_signal/goal4s_src.py (kernel),
experiments/standing_signal/analyze_goal4s.py (frozen analysis; docstring has the design), pack_goal4s.py. Inputs are the
300 SAE v4 transcripts you reviewed before (build_sae4.py). Component: goal presence (request visible vs hidden).
I will weigh your points: please separate (a) genuine errors (bugs that crash or give wrong numbers: hooks, masks,
positions, the neuron pre-hook on down_proj, ablation reference levels, log-prob indexing, the selection being fit
only on training domains, analysis maths) from (b) design opinions. Keep (b) short. Also estimate Kaggle runtime
(1200 footprint passes capturing 36 layers of residual + neurons; then 50 x 116 teacher-forced passes of ~750 tokens on
2x T4) and peak RAM. Do not edit files.
