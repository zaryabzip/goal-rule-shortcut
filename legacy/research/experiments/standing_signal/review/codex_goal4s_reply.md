I found **no clear crash or indexing bug in the kernel’s main path**. The concrete issues are mainly in analysis reporting, validation, and numerical reproducibility. No files were edited; no model run was performed.

**(a) Genuine errors and implementation discrepancies**

1. **Principal angles cover only 12 layers.** [analyze_goal4s.py:109](<research repo>/experiments/standing_signal/analyze_goal4s.py:109) uses `range(0, NL, 3)`, omitting 24 layers, including L35. That contradicts the stated all-layer analysis. Also, the per-layer necessity report promises intervals but prints only means and p-values at [line 154](<research repo>/experiments/standing_signal/analyze_goal4s.py:154). These are reporting omissions; the kernel captures all layers.

2. **The random principal-angle baseline is incorrect.** At [line 108](<research repo>/experiments/standing_signal/analyze_goal4s.py:108), the expected **mean cosine** for independent random five-dimensional subspaces of ℝ⁴⁰⁹⁶ is approximately **0.029**, not 0.05. A small CPU simulation confirmed this. The actual principal-angle calculation—singular values of `U @ V.T`—is correct.

3. **The advertised `INVALID` check is incomplete.** [analyze_goal4s.py:41](<research repo>/experiments/standing_signal/analyze_goal4s.py:41) checks hashes and item count, but not the expected key set, required conditions, shapes, or finite values. In particular, `sign_test` silently excludes NaNs because both comparisons return false. Thus an artifact containing 50 items but partly nonfinite scores could receive a verdict based on fewer valid pairs. Validate these explicitly before analysis.

4. **Offline analysis reconstructs different footprints from those used for intervention fitting.** The kernel fits using FP32 means but saves each condition’s means separately in FP16 at [goal4s_src.py:133](<research repo>/experiments/standing_signal/goal4s_src.py:133). Analysis subtracts those rounded means. Small clean–cut differences can lose precision through cancellation. This is a real numerical reproducibility discrepancy; its effect on this run is unknown. Saving FP32 means or FP32 differences would preserve the fitted footprints more faithfully.

The requested correctness checks otherwise look sound:

- **Hooks and masks:** attention receives the replacement mask through keyword arguments; `[1,1,T,T]` boolean masks have the correct SDPA polarity. `m[b:, a:b] = False` hides the span from every later position while retaining causal attention and original positions. This agrees with the [HF SDPA implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/integrations/sdpa_attention.py).
- **Neuron pre-hook:** `down_proj` receives `SiLU(gate_proj(x)) * up_proj(x)`, so this captures and modifies the intended SwiGLU neuron activations. Returning the replacement argument tuple is correct. See the [Qwen3 implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py).
- **Positions and masks:** residual sink masks are computed from clean activations and reused across conditions. Neurons use the same content positions in every condition. All 300 supplied rows have valid region/class lengths and cut bounds.
- **Reference levels:** `mu_req = mean(clean) − mean(clean−cut) = mean(cut)`. The residual intervention correctly sets the selected projected component to that training reference. Neurons implement the documented **mean-footprint subtraction**, rather than clamping every activation to a constant.
- **Log-prob indexing:** hidden states `[lo−1:T−1]` predict targets `[lo:T]`; class labels align. Final normalization is included through `model.model`.
- **Training-only fitting:** subspaces, reference means, neuron scales, sign consistency, selection, and neuron deltas exclude the held-out domain. I found no held-out leakage.
- **Analysis maths:** cross-projections, refitting during permutations, sign-test direction/tail, and Holm correction on `max(p_req_vs_irr, p_req_vs_size)` are correct. The damage-share formula matches the frozen definition, although a near-zero denominator makes it unstable.
- **Packing:** the existing packed kernel exactly matches the current source hash, all 300 inputs, and the intended 50 selected transcripts—10 per domain.

**(b) Design opinions — brief**

- Teacher-forced likelihood damage supports dependence of these continuations on the intervention; it does not establish inability to complete the task. The frozen verdict also permits “less improvement than controls” without an absolute decline from clean.
- For `all_size`, later-layer magnitudes are recomputed on the random intervention’s own trajectory. It matches the hypothetical request projection at that state, rather than replaying exactly the correction magnitudes from `all_req`. Single-layer matching is exact before intervention.
- The documented unequal-noise caveat for the held-out statistic is appropriate.

**Runtime and peak memory**

The actual inputs average **751.63 tokens**; the selected 50 average **751.60**, with **327.58 region tokens**. Total forward input is **5,261,240 tokens** across 7,000 passes.

The earlier [SAE3 Kaggle log](<research repo>/runs/standing_signal/sae3_out/standing-footprint-sae3.log) records 1,152 masked passes in approximately **439 seconds**, averaging 457 input tokens. That is a useful anchor, though this kernel adds substantially more capture hooks.

| Phase | Estimated time on 2× T4 |
|---|---:|
| 1,200 footprint passes, 72 captures/pass | 20–45 minutes |
| 5,800 teacher-forced scoring passes | 1–2.5 hours |
| Loading, fitting, saving | 5–20 minutes |
| **Total planning range** | **1.5–3.5 hours** |

These are estimates, not measurements of this kernel. `device_map="auto"` distributes layers; the two GPUs do not process two transcripts concurrently. The ten-hour budget appears generous under behavior comparable to SAE3. The footprint guard actually stops at **three hours**, before saving footprints.

- **GPU memory:** FP16 weights total **15.26 GiB**, roughly **7.63 GiB per GPU** when balanced. Expect approximately **9–12 GiB peak per GPU**, depending on placement and allocator behavior. The largest scoring softmax temporaries are about **0.53 GiB**. Nothing retains all layers’ token activations.
- **Host RAM:** persistent numerical arrays occupy approximately **0.77 GiB**, plus small fitting buffers. Budget roughly **3–6 GiB during computation** and **6–12 GiB peak including loading**, with loader-dependent uncertainty.
- **Offline analysis:** separately, the permutation loop performs **179,640 SVDs**. A local CPU microbenchmark projects about half an hour for those alone; allow longer on a slower CPU. This is outside the Kaggle kernel estimate.