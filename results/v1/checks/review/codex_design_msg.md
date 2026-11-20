You are reviewing a short experiment design (read-only). Report only real errors and real gaps that would make the
result wrong or uninterpretable. Do not widen the study (no new conditions, tasks or analyses unless a gap requires one).
Be concise: numbered points, each with the fix.

Design file: <research repo>/runs/realenv_v6c_checks/DESIGN.md

Background. Qwen3-8B. A "goal met" direction d (output of decoder block 23, unit vector) was built from written agent
stories (difference of means; frozen rules in experiments/realenv/v6/v6_analysis.py; vectors in
runs/realenv_v6b/directions.npz; S = 13.705). In run v6c (prompt steering, thinking off, add 4*S*d at block 23 to every
token from the last prompt token on), d+4 made the model reply on its FIRST turn with zero tool calls in 16/18 runs vs 0
runs in every control (none, d-4, rand1+-4, rand2+4, colmatch+-4). Replies: coding/policy falsely claim the work was done
("has been written", "I have read the policy"), support tasks draft the answer in chat without reading the document,
data tasks say "Let me start..." and stop. Data: runs/realenv_v6c/steer_prompt_off_partial.jsonl; earlier review:
runs/realenv_v6c/analysis/codex_v6c_reply.md. Open question: does d+ make the model BELIEVE the task is complete, or does
it only push it into "reply in chat instead of calling tools" mode?

The design has two checks: (1) ask the model "is the task complete?" (yes/no next-token probabilities) under steering,
with fixed unsteered context content, yes-bias controls and equal-norm random/colmatch controls; (4) build a
"reply instead of tools" control direction from instruction contrasts on build tasks, steer at the same norm, and
compare the first-turn reply types (blind labels) with d+4.

Code that the new kernel reuses: experiments/realenv/v6/colab_v6_runner.py (hooks, chat template, parser, sampling).
States: runs/realenv_v6b/states_off.json and runs/realenv_v6b/untouched_off.jsonl. Task prompts are in the notebook
experiments/realenv/v6/colab/realenv_v6c_steer.ipynb (cell 2, gzip+base64 JSON); a decoded copy is at
runs/realenv_v6c_checks/work/v6_data.b64 (same content).

Hardware: Kaggle 2x T4, fp16 (v6b/v6c ran bf16 on A100/L4); sanity step S1 compares projections with v6b.

Check especially: confounds in the reply-direction construction; whether the check-1 contexts/questions/spans and the
yes-bias correction answer the belief question; whether the decision rules are sound and powered enough to say
something with n = 12 tasks x 2 repeats; any implementation trap in the token surgery for the states.
