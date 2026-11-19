Design + code review before a Kaggle 2x T4 run (read-only; defects only, file:line, severity; concise). Repo: current directory.

Task (from the user via the main session): a neuron-level test of the goal-met signal. On the v6 real-task stories (24 tasks;
wrong-result 2x2 = request A/B x work A/B; goal met only when work matches request), read every MLP neuron (down_proj input,
all blocks) at the decision token; select neurons following goal met = the interaction (AA+BB)-(AB+BA), consistent across build
families, not the request or work factor alone; check on held-out families; compare with the goal-met direction (L24);
causal: clamp them to met values in not-met stories and the reverse, against matched random neuron sets (same blocks and
spread, as in runs/goal_knob_local/qwen3_8b/neuron_clamp.py), measuring the next-move log-odds and the direction's reading
downstream. Context: an earlier neuron lead (Exp QN, 64 neurons, mostly blocks 19-20) followed a goal sentence but clamping
did nothing beyond random.

Code: experiments/realenv/v6/neuron_goal_src.py (the frozen design is its header), packer pack_neuron_goal.py (data:
runs/realenv/v6/set.json, runs/realenv/goal_v5.json; rules experiments/realenv/v6/v6_analysis.py). Note: goal_v5 is one task
only, so selection uses the v6 2x2 (12 build tasks, 3 domains) and v5 is read as an extra check.

Check: correctness (hooks on down_proj input with device_map auto across 2 GPUs, clamping only the last position, the
residual read after block 24, log-odds, selection rule and thresholds, matched random sets, held-out stats, overlap
computation, shares), statistical soundness of the selection/held-out/clamp comparisons (paired by task?), anything that
makes the result uninterpretable (e.g. single-position clamp too weak by construction, neurons after block 24 cannot change
the L24 reading), runtime or memory risks on 2x T4 fp16, and whether the outputs suffice for a clean report. Blockers first.
