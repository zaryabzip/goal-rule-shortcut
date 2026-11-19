Read-only, genuine errors only (crashes or wrong numbers), fast please. experiments/standing_signal/colab_goal4_runner.py
runs on Colab A100 80 GB with transformers 4.57.1 (pinned in the notebook), Qwen3-8B bf16, thinking ON, continuous
batching with left padding, a per-layer self_attn pre-hook that injects a custom bool mask [B,1,q,kv], explicit
position_ids, DynamicCache, subspace/neuron edits per batch row. Check for: crashes (APIs in 4.57.1, shapes, the decode
loop, the check() function, footprints() with output_hidden_states, the hooks), wrong masking/positions with left
padding, wrong thinking-budget forcing, memory blow-ups (TOKEN_BUDGET sizing vs prefill activations), and scoring
functions. Inputs: runs/standing_signal/goal4_beh.json, goal4_beh_msgs.json, sae4_inputs.json, goal4n_neurons.json.
List only real bugs with exact fixes. Do not edit files.
