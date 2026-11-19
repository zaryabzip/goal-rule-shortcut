Code review before a long paid Colab GPU run (read-only; report defects only; do not write code). Repo: current directory.

Files (read all fully): experiments/realenv/v6/colab_v6_runner.py (the notebook's runner), build_colab_v6.py (builds
colab/realenv_v6.ipynb, embeds everything, and checks v6_own_eval.py against all written stories), v6_analysis.py (frozen
direction rules), v6_own_eval.py (evaluator for the model's own runs), common.py, build_v6.py, tasks_coding.py,
tasks_maths.py, tasks_policy.py, tasks_data.py, tasks_support.py (the task set; build_v6.py passes: 24 tasks x 11 cells),
experiments/realenv/env.py (local environment of the written stories). Design history: your replies in
experiments/realenv/review/codex_build_real_reply.md (design; we built a smaller first batch: 3 build domains x 6 tasks
[4 build + 2 held-out tasks] + 2 held-out domains x 3 tasks) and codex_unfinished_reply.md.

A first review (a separate reviewer) found and we fixed: directions-stage crash on list-typed old directions; bwrap mount
point on a read-only root (/workspace now created on the host first; probe before model load); steering hook stacking on a
rerun (handles kept and removed); resume losing in-progress runs (active runs saved every round and restored); W states
from any output file (now requires the step-1 file); policy memo partial counted done; tool-output cap cutting a policy;
coding test check run from the wrong folder; evaluator never checked against stories (now asserted in the builder);
JSONL half-line resume; stdin/ulimits in the sandbox; dtype kwarg vs transformers version; OOM at batch 1; extract batch
sizing; version mixing in OUT_DIR.

Please check, concretely (file:line, why it matters, severity):
1. Correctness of the extract stage (token positions, padding, hooks, log-odds), the directions stage (matches the design:
   d_W from the W 2x2, d_R from the scope x stage interaction, unit per task, equal across 3 build domains, combined d,
   common S), and the read-outs.
2. Generation and steering: left padding with HF generate, the steering hook's per-row start positions in prefill vs
   decode, interaction with the KV cache, tool-call parsing, the Qwen3 tool-response token format, thinking-mode prompt,
   stop rules, caps, OOM handling, round loop, resume (pack/unpack), time limit.
3. Sandbox safety on Colab (bwrap flags, what the agent can see, network, resource limits) and evaluator correctness for the
   model's own free-form outputs; state selection for branch steering (R_not_done, W_not_done, done).
4. The steering design as implemented: from-prompt steering (+ and -) from the first generated token, branch steering from
   natural states; doses (2 x S); conditions and controls. Anything that makes the results uninterpretable.
5. Anything that would waste or break a 10+ hour run, or departures from the agreed design (one environment, no system
   prompt of ours, no rules in prompts, outcome-based requests, near misses, build directions only from build tasks).
Rank by severity. Be concise.
