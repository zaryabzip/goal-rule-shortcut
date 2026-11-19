# 01 Methods: alternatives to sentence-swap difference-of-means

Angle: interpretability methods that can (a) find goal, rule and shortcut representations and (b) test that they are separable.
Model: Qwen3.5-9B (hybrid Gated DeltaNet + full attention every 4th block, hidden 4096, thinking model).
Constraint: inference only. Small probes, rotations, SAEs and erasers trained on activations are allowed.
Date: 2026-10-21. No model was run for this report.

## 0. Our failures, in one list (used in the table)

- F1 Wording: the goal direction reads firm-vs-hedged wording.
- F2 Topic: the rule direction reads "special-casing is mentioned", not "forbidden".
- F3 Number: 20-50% of the shortcut direction is "a looser number".
- F4 Shared text: the same swapped sentence appears in every task, so cross-task transfer is near-automatic.
- F5 Off-policy: everything is read on hand-written text, not on the model's own behaviour.

Key idea from this review: most good methods do not remove these confounds by magic.
They give a way to *name the confound as a nuisance variable and test against it*.
The best methods make the nuisance part of the objective (RAVEL "Iso" score) or erase it first (LEACE).

## 1. Method table

Read depth key: FULL = method and results sections read; PART = key sections read; ABS = abstract only.

| # | Method | What it isolates | Evidence it separates concepts (paper, finding) | What "separable" means under it | Fit to our setup | Cost | Effect on our failures F1-F5 | Main risk |
|---|---|---|---|---|---|---|---|---|
| 1 | Activation patching / causal mediation (component level) | Which layer x position x component carries the difference between two inputs | Vig 2004.12265: mediation of gender bias through heads (ABS). Heimersheim & Nanda 2404.15255 (PART): patch with a counterfactual input to "choose which bit to change and control for the others". Zhang & Nanda 2309.16042 (ABS): metric and corruption choice change the localisation. | Two factors are separable if they are carried by different components or positions (patch goal pair vs rule pair, compare the effect maps). | Good. Plain PyTorch forward hooks on `model.model.layers[i]` work. Hybrid issue: in 3 of 4 blocks the past reaches the read point through the DeltaNet recurrent state, not through attention. Patching the residual at the read token only changes the state from that token on. Patch at the swapped-sentence tokens too, or patch the recurrent state. | Low. Forward passes only. Mac MLX 4-bit for sweeps; A100 bf16 to confirm. | Localises, does not fix F1-F3 by itself. With 2x2 counterfactual pairs (wording-only, topic-only, ban-only) it shows if "wording" and "ban" use the same sites. | Component-level maps are coarse. Same site can hold many concepts. Backup behaviour hides effects. |
| 2 | Attribution patching (AtP, AtP*) | Fast linear estimate of #1 for all components | Kramar 2403.00745 (ABS): scalable approximation, with stated failure modes. Used in Marks 2403.19647 (PART). | Same as #1. | Good for a first sweep over 32 layers x many tokens. Needs one backward pass. | Low (one forward + one backward per pair). | As #1. | Linear approximation fails where effects saturate. Confirm top sites with real patching. |
| 3 | Distributed Alignment Search (DAS) / interchange intervention training | A learned k-dim linear subspace (rotation) whose swap from source to base changes the output as a hypothesised causal model predicts | Geiger 2303.02536 (PART): learned rotation, IIA metric, 100% IIA on an NLI variable. Boundless DAS 2305.08809 (FULL main text): on Alpaca-7B, instruction "say yes only if it costs between X and Y", left/right boundary variables reach IIA 0.86-0.90 at task acc 0.85; wrong hypotheses peak at ~0.72; alignment holds for unseen brackets (0.94-0.95), irrelevant context (0.83) and sibling instructions (0.83). CausalGym 2402.12560 (PART): DAS gives the most causally effective features, then probes, then diff-of-means; PCA and k-means worse. | A factor has its own subspace if swapping that subspace reproduces the counterfactual output of that factor (high IIA) at a site, and the IIA pattern is structured. A wrong hypothesis gives low IIA. | Good fit. Our task is close to the Boundless DAS task (an instruction with a constraint and numbers). Needs gradients through the frozen 9B model: A100 bf16 is fine; Mac MLX 4-bit is awkward. pyvene may not map Qwen3.5; write hooks. | Medium. Rank-k rotation on 4096 dims, ~1-3k pairs, a few layers. Roughly GPU-hours, not days. | Directly attacks F4: source and base can come from different tasks and wordings, so the subspace must carry the *value*, not the words. F1-F3 are handled only if nuisance pairs are added (see #4). | Too expressive: DAS can fit arbitrary input-output maps (CausalGym found DAS not more selective than probes once a control task is used). Makelov 2311.17030 (PART): subspace patching can activate a dormant pathway; MLP-hidden subspaces are most prone; residual stream is less prone. Reply: Wu 2401.12631 (ABS). |
| 4 | Multi-task DAS (MDAS) with Cause and Iso scores (RAVEL) | One subspace per attribute that changes its own attribute (Cause) and leaves the others unchanged (Iso) | Huang 2402.17700 (FULL main text): Llama2-7B, disentangle score (mean of Cause and Iso): MDAS 60.1 / 65.6, DAS 56.5 / 57.3, RLAP 48.8 / 50.9, SAE 48.6 / 46.8, PCA 39.5 / 39.1, full-vector 40.5 / 39.5. Some pairs (country-language, latitude-longitude) stay entangled under all supervised methods. Attributes disentangle more in later layers (Iso 0.5 to 0.8 from layer 8 to 16). | The cleanest definition we found. Build a 3x3 (or larger) Cause matrix: row = subspace patched, column = attribute read out. Separable = high diagonal, low off-diagonal. Failure to separate is itself a result ("goal and shortcut are one variable here"). | Good, same compute as #3. Needs a readout per attribute (e.g. next-token probabilities of short forced answers). | Medium (k objectives instead of 1). | Best handle on F1-F3: treat wording, topic-mention and number-looseness as extra attributes in the Iso loss. Then the goal subspace is trained to NOT move under wording-only swaps. | Needs a behavioural readout per factor. Our readouts are forced next-token answers (off-policy). Iso is only as good as the nuisance list. |
| 5 | Causal abstraction theory; HyperDAS | Formal frame for #3/#4; HyperDAS learns the site and subspace with a hypernetwork | Geiger 2301.04709 (ABS). Sun 2503.10894 (ABS). Sutter 2507.08802 (PART): with non-linear alignment maps any network maps to any algorithm, even a random model reaches 100% IIA on IOI. | Only meaningful with a constrained (linear, low-rank) map. | Theory is free. HyperDAS: heavier than DAS. | n/a / high | Warns us: keep maps linear and low-rank, report rank. | Over-powerful maps give false separability. |
| 6 | Concept erasure: LEACE (closed form), INLP, RLACE; amnesic probing | Removes all *linear* information about a label from activations, with minimum change | Belrose 2306.03819 (FULL via PDF text): linear guardedness holds iff class-conditional means are equal; LEACE is the least-squares eraser; for POS it removes rank 17 vs 360 for INLP (20 iterations). Concept scrubbing at every layer of LLaMA-7B raises perplexity from 0.69 to 1.73 bits/byte, random erasure leaves 0.69. Elazar 2006.00995 (PART): probe accuracy did not correlate with causal importance (Spearman 8.5, p 0.87); use a random-direction control. INLP 2004.07667, RLACE 2201.12091 (ABS). Kernel erasure 2201.12191 (ABS): non-linear erasers do not transfer across kernels. | Erase A, then test B. Separable if B stays decodable (with a selective probe) and B's behavioural effect stays, while A's effect goes. Asymmetry gives order: if erasing "forbidden" kills the "shortcut" signal but not the reverse, rule is upstream. | Very good. Forward only. Fit needs covariance of 4096-dim states: use many token positions or shrinkage. Mac is fine for fitting; patch-in at inference on A100 or Mac. | Low (minutes). Library: EleutherAI concept-erasure. | Strong for F1-F3: erase the nuisance first ("firmness", "hardcoding-mentioned", "looser number"), then re-derive goal/rule/shortcut. Because guardedness = equal class means, any later diff-of-means is blind to the erased nuisance. | Linear only. Non-linear leftovers can still drive behaviour. Erasure needs labels for the nuisance, so unknown confounds stay. |
| 7 | Probing with control tasks (selectivity); MDL probing | Whether a label is *easily* readable vs memorised by the probe | Hewitt & Liang 1909.03368 (PART): MLP probe POS 97.3 vs control 92.8 (selectivity 4.5); linear probe 97.2 vs 71.2 (selectivity 26.0). Voita 2003.12298 (ABS). CausalGym 2402.12560 (PART): control task = map labels to arbitrary tokens; selectivity = task minus control. | A concept is present if a simple probe is selective. Two concepts are separable if each probe is selective and the probe for A fails to predict B on a factorial set where A and B are decorrelated. | Very good, cheap. | Very low. | Helps F4: a control task with the same shared sentence but random labels shows how much "transfer" comes from the shared words. | Decodable is not used (amnesic result). Gives no causal evidence. |
| 8 | Supervised direction baselines: diff-of-means, LDA, logistic probe, ReFT-r1 | One direction per label | AxBench 2501.17148 (PART): for concept detection, DiffMean, probe and ReFT-r1 are best (no significant difference); SAEs not competitive; for steering, prompting beats all. Tigges 2310.15154 (PART): DAS, mean-difference, LR, PCA, k-means give very similar sentiment directions; ablating the DAS direction cuts logit difference 71%; random directions <1%. | As in our current method. | This is what we do now. Keep as a baseline in every comparison. | Very low. | Does not fix F1-F5 alone. | Same as now. |
| 9 | Sparse autoencoders (SAEs) | An unsupervised dictionary of sparse features per layer | Qwen-Scope 2605.11887 (PART: sections 1-3): official SAEs `SAE-Res-Qwen3.5-9B-Base-W64K-L0_{50,100}`, residual stream, all 32 layers, width 65,536, TopK 50 or 100, trained on the *Base* model with in-house pretraining data. Model card says use on post-trained checkpoints is "also reasonable" but not tested. Negative evidence: RAVEL (SAE 47-49 vs MDAS 60-66); MIB 2504.13151 (PART): SAE features "not better than neurons" for causal variable localisation, DAS best; AxBench (above); Kantamneni 2502.16681 (ABS): SAE probes do not beat baselines across 4 hard regimes; Paulo 2501.16615 (ABS): only ~30% of features shared across seeds; Heap 2501.17727 (ABS): SAE metrics look similar on random transformers. | Separable if goal, rule and shortcut map to different features (or disjoint feature sets) that each have a causal effect. | Weights exist (Base model). Check reconstruction on Qwen3.5-9B thinking-model activations first (FVU and CE-loss increase when splicing). A community SAE (kroonen-ai/sae-qwen3.5-9b, layer-16 MLP output, 16k) exists; not checked. | Low to use; high to train our own. | Unsupervised, so not tied to our hand-written swaps (helps F4/F5 when run on on-policy rollouts). Feature labels can show what the current directions read (wording, topic). | Benchmarks say SAEs lose to supervised methods for isolating a known variable. Base-vs-thinking mismatch. Features split and are seed-dependent. |
| 10 | Transcoders, attribution graphs / circuit tracing | Feature-level circuits through MLPs; graph of which features cause which | Dunefsky 2406.11944 (ABS). Circuit tracing (Ameisen et al. 2025, transformer-circuits.pub, not arXiv; not read). Public tools support Gemma-2-2B, Llama-3.2-1B, Qwen3-4B; OpenMOSS "complete replacement models" for Qwen3-1.7B (Neuronpedia blog; not read in full). | Separable if goal/rule/shortcut features sit on different paths to the decision token. | Poor. No transcoders for Qwen3.5 found. Hybrid DeltaNet blocks are not covered by current tools. Long thinking traces make graphs huge. | Very high (train cross-layer transcoders). | Could in principle trace on-policy decisions. | Out of scope for one student in weeks. |
| 11 | Crosscoders / model diffing (Base vs post-trained) | Features that exist only in the post-trained model | Minder 2504.02922 (ABS): L1 crosscoders falsely mark shared concepts as chat-only; BatchTopK + Latent Scaling fixes much of this; finds chat-only refusal and "false information" latents. | Goal-pursuit or rule-following features that appear only after post-training. | Possible: Qwen3.5-9B-Base and Qwen3.5-9B both exist. | High (train a crosscoder on two 9B models). | Off our main question. | Cost; artifacts. |
| 12 | Multi-dimensional subspaces, concept cones, representational independence (RepInd) | k-dim cones of directions that all mediate a behaviour; directions that do not change each other under ablation | Wollschlager 2502.17420 (FULL main text): refusal is mediated by cones up to 5-dim, incl. Qwen2.5; orthogonal directions are NOT independent (ablating one lowers the other downstream); RepInd = ablating A does not change cos(x, B) at any later layer, and vice versa; ablating top-k RepInd directions adds up, ablating DiM from several layers does not. | Strong, practical definition: A and B are separable if ablating A (at all layers) leaves the expression of B unchanged at every later layer, and vice versa, and each still changes behaviour. | Very good. The test is forward-only. Finding RepInd directions needs gradients (A100). | Low (test) / medium (optimise). | Tests whether our "forbidden" and "shortcut" directions are one mechanism. Does not fix F1-F3 by itself. | Cosine tracking is one proxy. Gradient-found directions can be off-distribution. |
| 13 | Unsupervised subspace: PCA, ICA, k-means | High-variance or independent axes | RAVEL: PCA ~39 (same as full vector). CausalGym: PCA and k-means much worse than supervised. Yamagiwa 2305.13175 (ABS): ICA gives interpretable axes in embeddings. Tigges: PCA direction close to supervised for sentiment. | Separate axes for separate factors, found without labels. | Cheap. | Very low. | Useful only for exploration. | Top variance is usually position, length, format, not our concepts. |
| 14 | Linear representation hypothesis, causal inner product | An inner product under which causally separable concepts are orthogonal | Park 2311.03658 (PART): two concepts are "causally separable" if they can vary freely; under the causal inner product (estimated from the unembedding covariance) their representations are orthogonal; an unembedding representation ignores correlated off-target concepts, unlike a probe. Park 2406.01506 (ABS): hierarchical concepts are orthogonal. Wollschlager notes Euclidean orthogonality does not imply independence. | Measure angles between goal/rule/shortcut directions in the whitened (causal) metric, not raw cosine. | Partial. Theory is for final-layer concepts defined by output word pairs. Our concepts are not word pairs. Whitening by activation or unembedding covariance is still a cheap improvement over raw cosine. | Very low. | Small help: raw cosine between our directions can mislead. | Assumptions do not hold mid-network. |
| 15 | Temporal Feature Analysis (time-aware dictionary) | Splits each state into a part predictable from context and a novel part | Lubana 2511.01836 (PART: abstract, intro): SAEs assume concepts independent across time (stationary); LM states are non-stationary; the new method finds event boundaries and garden-path parses. | Goal/rule as slowly varying "context" components vs shortcut decision as a "novel" component. | Possible for the long-task idea; new, little tooling. | Medium. | Fits the user's long-trajectory idea better than SAEs. | Untested on agent traces; no labels. |
| 16 | On-policy readout and resampling (natural counterfactuals) | Directions read on the model's own rollouts; counterfactual importance of each sentence | Wu & Tang 2604.01476 (FULL main text): shortcut / deception / eval-awareness directions from 80 *non-coding* contrastive pairs; projected on coding RL rollouts, shortcut separates hack vs non-hack with AUC 97.0; control directions (verbosity, formality, code style) AUC 51-57. Bogdan 2506.19143 (PART): resample 100 continuations from each sentence; counterfactual importance = KL of answer distribution; planning and uncertainty sentences matter most. Wilhelm 2603.04069 (PART): token-level SAE+probe monitor; hack signal appears early in CoT (fine-tuned adapters, not our setting). | A concept is "used" if its projection predicts the model's own later choice beyond the other concepts, and steering it changes the resampled choice rate. | Good. We already have 4,800 bf16 trajectories. Resampling is costly but runs in standard inference. | Medium (resampling). | Fixes F5 and most of F4: the prompt is identical across natural pairs, and directions come from other domains. | Correlation only unless paired with steering. The branch text itself differs after the choice, so read *before* the choice. |

## 2. Top 3 recommendations

All three keep the current diff-of-means as a baseline. All three need explicit "yes" before any model run.

### R1. Causal separability matrix with multi-task DAS (RAVEL-style Cause/Iso), nuisance factors included

Why: it is the only method with published evidence that it *isolates* one attribute from named others (RAVEL), and it is close to our task (Boundless DAS on a constraint instruction with numbers).

Sketch:
1. Build a factorial prompt set: goal pressure (high/low) x rule (ban present / topic-matched non-ban) x shortcut available (yes/no). Add nuisance factors as separate counterfactual pairs: wording firmness, hardcoding mentioned without ban, looser number without opening the shortcut. Use many paraphrases and several task families, so source and base rarely share a sentence.
2. Readout: one short forced answer per factor (e.g. probability of "special-case" vs "fix" vs "report" at a fixed decision point). Keep the readouts fixed across tasks.
3. For each factor F, train a rank-k DAS subspace at a residual-stream site (Makelov: prefer residual stream). Loss = Cause(F) + mean Iso over the other factors AND over the nuisance factors.
4. Report the full Cause matrix (rows: patched subspace; columns: factor and nuisance readouts), as in RAVEL Fig. 3a.
5. Controls: random rotation of the same rank; CausalGym control task (arbitrary label tokens) for selectivity; held-out task families and held-out wordings; rank sweep (Sutter: keep maps low-rank).
6. Hybrid model: run the intervention at the swapped-sentence positions and at the read position; also test patching the DeltaNet recurrent state at the read position.
Separability verdict: high diagonal and low off-diagonal on held-out tasks. A block that will not separate (e.g. goal with shortcut) is a reportable finding.
Cost: A100 bf16, a few GPU-hours per factor-layer. Forward-only checks on Mac.
Risk: readouts are forced next-token answers, not free behaviour. Validate the final subspaces by sampling free continuations once.

### R2. Erase-then-test: LEACE nuisance scrubbing + representational independence (cheap, Mac-friendly)

Why: forward-only, minutes of compute, and it gives a direct yes/no on our three known confounds.

Sketch:
1. Fit LEACE erasers for each nuisance at each layer: firmness, hardcoding-mentioned, looser-number. Fit sequentially across layers (concept scrubbing) so later layers see scrubbed input.
2. In the scrubbed model, re-derive goal, rule and shortcut directions (diff-of-means). Because guardedness means equal class means, the new directions cannot read the erased nuisance linearly.
3. Test each new direction: (a) selective probe accuracy vs a control task; (b) behavioural effect by addition/ablation vs random directions of equal norm (Elazar control).
4. Cross-erasure matrix: erase A, measure B (probe selectivity and behaviour). Report asymmetries.
5. RepInd test (Wollschlager): ablate direction A at all layers, track cos(x, B) at every later layer, and the reverse. Report whether our form/topic-matched "forbidden" direction and the shortcut direction are representationally independent.
Separability verdict: B survives erasure of A (and of all nuisances), and RepInd holds both ways.
Cost: minutes per fit; Mac MLX 4-bit for exploration, A100 bf16 to confirm.
Risk: linear only. Unknown confounds stay. Covariance in 4096 dims needs thousands of samples or shrinkage.

### R3. On-policy test: off-domain directions read on the model's own rollouts, with resampling

Why: it attacks F4 and F5 together. Directions come from other domains and other wordings; the test data is the model's own behaviour with an identical prompt.

Sketch:
1. Extract goal, rule ("forbidden") and shortcut directions from *non-coding*, varied-wording contrastive sets (as in 2604.01476), plus nuisance directions (firmness, topic, number) and style controls.
2. Use the existing 4,800 bf16 trajectories. Label special-casing vs not. Project activations per sentence of the thinking trace.
3. Pick ~50 prefixes before the first commitment sentence. Resample each 20+ times to get p(hack | prefix) (Thought Anchors method).
4. Regress p(hack) on the projections. Separability test = each concept explains variance *beyond* the others and beyond nuisance and style directions (partial R^2 or conditional AUC).
5. Causal check: add or ablate each direction at the prefix, resample, and compare the change in p(hack) between concepts.
6. Optional exploration: on the same prefixes, diff Qwen-Scope SAE features (Base SAEs; check reconstruction first) between high-p and low-p prefixes and label the top features.
Separability verdict: distinct concepts give independent predictive and causal effects on the model's own choice.
Cost: resampling 50 x 20 continuations of ~2k tokens (~2M tokens) on A100; projections are cheap.
Risk: correlational until step 5. After the choice the text differs, so read before the choice. Base SAEs may not fit the thinking model.

## 3. Short note on the user's long-task drift idea

- Natural variation over a long trajectory is a good *test bed* (for R3 and RQ2), not a separation method by itself.
- Drift co-varies with position, length, topic shifts and activation norm growth. These are new confounds, and there are no per-step labels for "current goal" or "current rule".
- Lubana 2511.01836 shows LM states are non-stationary, so plain SAEs and fixed directions can mislead over long contexts.
- Useful version: train directions elsewhere (R1/R2), then *measure* them along long trajectories, and use resampling at points where the choice changes. Use position-matched controls.

## 4. Practical notes for Qwen3.5-9B

- Hooks: `model.model.layers[i]` forward hooks give the residual stream (as in the Qwen-Scope card). pyvene/nnsight support for the hybrid model is not checked.
- Recurrent state: in DeltaNet blocks, information from an early sentence reaches later tokens through the recurrent state. Residual patching at the read token alone may miss it.
- No 2025-2026 arXiv paper on patching Gated DeltaNet hybrids was found. One Research Square preprint (rs-11201314) reports patching on hybrid Gated DeltaNet models; not read, not peer reviewed.
- Qwen-Scope SAEs are for Qwen3.5-9B-*Base*. Measure fraction of variance unexplained and CE-loss increase on our thinking-model traces before trusting features.

## 5. References (arXiv IDs verified via the arXiv API on 2026-10-21)

| ID | Short title | Read depth |
|---|---|---|
| 2402.17700 | Huang et al., RAVEL: disentangling LM representations (MDAS) | FULL main text |
| 2305.08809 | Wu et al., Boundless DAS (Alpaca price tagging) | FULL main text to sec. 4.5 |
| 2303.02536 | Geiger et al., Distributed Alignment Search | PART (intro, method, IIA) |
| 2311.17030 | Makelov et al., Subspace activation patching illusion | PART (sec. 1-3, 8) |
| 2401.12631 | Wu et al., Reply to Makelov et al. | ABS |
| 2301.04709 | Geiger et al., Causal abstraction: theoretical foundation | ABS |
| 2503.10894 | Sun et al., HyperDAS | ABS |
| 2507.08802 | Sutter et al., Non-linear representation dilemma | PART (abstract, intro) |
| 2402.12560 | Arora et al., CausalGym | PART (methods, selectivity, results) |
| 2504.13151 | Mueller et al., MIB benchmark | PART (causal variable track) |
| 2306.03819 | Belrose et al., LEACE | FULL (via PDF text) |
| 2006.00995 | Elazar et al., Amnesic probing | PART (method, controls, results) |
| 2004.07667 | Ravfogel et al., INLP | ABS |
| 2201.12091 | Ravfogel et al., RLACE | ABS |
| 2201.12191 | Ravfogel et al., Kernelized concept erasure | ABS |
| 1909.03368 | Hewitt & Liang, Control tasks | PART (intro, results) |
| 2003.12298 | Voita & Titov, MDL probing | ABS |
| 2311.03658 | Park et al., Linear representation hypothesis, causal inner product | PART (sec. 2-3) |
| 2406.01506 | Park et al., Categorical and hierarchical concepts | ABS |
| 2502.17420 | Wollschlager et al., Refusal concept cones, representational independence | FULL main text |
| 2501.17148 | Wu et al., AxBench | PART (abstract, results) |
| 2310.15154 | Tigges et al., Linear representations of sentiment | PART (methods, results) |
| 2403.19647 | Marks et al., Sparse feature circuits (SHIFT) | PART (method, SHIFT) |
| 2605.11887 | Qwen Team, Qwen-Scope SAEs | PART (sec. 1-3, Table 1) + HF model card |
| 2502.16681 | Kantamneni et al., Are SAEs useful? Sparse probing | ABS |
| 2501.16615 | Paulo & Belrose, SAEs on same data learn different features | ABS |
| 2501.17727 | Heap et al., Auto-interp metrics do not distinguish trained and random transformers | ABS |
| 2503.09532 | Karvonen et al., SAEBench | not read (title verified) |
| 2502.04878 | Leask et al., SAEs do not find canonical units | not read (title verified) |
| 2406.11944 | Dunefsky et al., Transcoders | ABS |
| 2504.02922 | Minder et al., Crosscoder sparsity artifacts | ABS |
| 2305.13175 | Yamagiwa et al., ICA on embeddings | not read (title verified) |
| 2004.12265 | Vig et al., Causal mediation analysis | not read (title verified) |
| 2309.16042 | Zhang & Nanda, Best practices of activation patching | not read (title verified) |
| 2404.15255 | Heimersheim & Nanda, How to use activation patching | PART (sec. 1-2) |
| 2403.00745 | Kramar et al., AtP* | not read (title verified) |
| 2511.01836 | Lubana et al., Priors in time (Temporal Feature Analysis) | PART (abstract, intro) |
| 2604.01476 | Wu & Tang, Reward hacking via representation engineering | FULL main text |
| 2603.04069 | Wilhelm et al., Monitoring reward hacking via activations | PART (sec. 1-4.1) |
| 2506.19143 | Bogdan et al., Thought Anchors | PART (sec. 2-4) |
| 2410.14516 | Heo et al., Instruction-following dimension (tied to phrasing) | PART (findings) |
| 2507.21509 | Chen et al., Persona vectors | ABS |
| 2406.11717 | Arditi et al., Refusal mediated by a single direction | not read (title verified) |
| 2310.01405 | Zou et al., Representation engineering | not read (title verified) |

Not arXiv: Ameisen et al. 2025 "Circuit tracing" (transformer-circuits.pub), not read. Hugging Face card `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50`, read.
