Recheck (read-only; do not edit files). You reviewed v2 of experiments/standing_signal/FOOTPRINT_DESIGN.md (your reply: experiments/standing_signal/review/codex_v2_reply.md). It is now v4, after your review and a second critic's. The target is now explicitly task-general standing signals ("I have a goal / a rule / there is a shortcut"); the pilot is a method test with a go/no-go rule for a scale-up.
Constraints: no contrastive pairs, no difference of means (no averaging of activations across conditions); steering only as a secondary check; patching the model's own cut-run state is allowed.
Please check, short and ranked:
1. Did v4 fix your v2 points correctly? Anything still wrong (cutoff + hub-cut logic, factorial, joint goal+rule cut, action indexing, go/no-go rule)?
2. Is the go/no-go rule sound and fixed enough to not be gamed after seeing results?
3. Scale-up section: is "per-task footprint subspaces and their common subspace fit on build domains, tested by energy share on held-out domains vs material-sentence footprints" free of difference-of-means? Better non-DoM ways to get the shared (task-general) part?
4. Anything that would waste the Kaggle run.
