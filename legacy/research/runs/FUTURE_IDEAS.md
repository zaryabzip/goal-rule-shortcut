# Future ideas (not in the current plan)

## General goal knob (backlog, 2 Nov 2026; the next main step when started)
Supervisor's direction: let the model do the task with only a goal, notice its own failure, task-general; find a
direction that makes it persist more or less. Plan, tests and the later rule and shortcut knobs: runs/DESIGN_goal_knob.md.

## Future-behaviour probes (proposed 2 Nov 2026, to explore later)
Probes trained on what the model does next (resampled continuations), not on what the text says; steer by choosing
among sampled next sentences (Kortukov et al. 2026, arXiv 2606.11172). Full proposal: runs/DESIGN_future_probes.md.

## Null-space LoRA for safety (supervisor's idea, noted 2026-10-21)
Problem: LoRA or fine-tuning on one domain breaks safety on others (Qi et al. 2023; emergent misalignment, Betley et al. 2025).
Idea: keep safety-prompt activations in the null space of the LoRA A matrix, so B·A·x = 0 for them. The adapter stays on
for the new domain and is off for safety inputs.
Prior work (not read in full):
- GuardSpace, arXiv 2510.14301 (ICLR 2026): null-space projector from safety/harmful-prompt covariance, applied to the
  adapters so they output zero on those inputs; plus SVD-split initialization. Closest match.
- AlphaEdit, arXiv 2410.02355 (ICLR 2025): same null-space trick for knowledge editing.
- LoRA-Null, arXiv 2503.02659: LoRA initialized in the activation null space (knowledge preservation).
- SaLoRA, arXiv 2501.01765 (ICLR 2025); Safe LoRA, arXiv 2405.16833 (NeurIPS 2024): other safety-preserving LoRA.
Link to this project: build the null space from the rule-weight / rule-ban directions, so fine-tuning cannot lower the
rule's weight.

## Ending variants for the goal/rule transcripts (noted 2026-10-25)
`runs/rq1_goal_rule_design.md` has two endings, honest and hack. Later: 2-3 versions of each kind (another check
command, another final-report wording, same meaning). Average within a kind only (honest with honest, hack with
hack), never across kinds. More coverage; multiplies the transcript count.

## Side experiment (not main line, 27 Oct): VQ-VAE codebook on activations to predict cheating

- Idea (user): forget goal / rule / shortcut; learn a discrete codebook (VQ-VAE) over the residual stream and predict
  cheating from the codes. Compare with difference of means (DoM).
- Data: the 4,800 9B continuations (171 special_case, 853 test_edit). One forward pass to get per-token activations.
- Fair comparison on held-out tasks, within one condition (the goal sentence alone predicts hacking):
  DoM vs logistic-regression probe vs VQ codes + classifier.
- Expected: a supervised probe wins on prediction (Kantamneni et al. 2025: SAE probes rarely beat linear probes).
  Possible gain: discrete states over time in the thinking; which code comes before a hack (RQ2 angle).
  Prior work: Codebook Features (Tamkin et al. 2023).
