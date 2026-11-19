# Wording sensitivity of concept directions: literature log

Started 2026-10-26. Running log. Each entry: query or paper, then a short note.
Problem: goal/rule difference-of-means directions change with wording; we want a meaning-level direction without a behaviour contrast and without a different-topic control.

## Log

### Lead 1. Contrast-Consistent Search (CCS)
- Read: Burns, Ye, Klein, Steinhardt. "Discovering Latent Knowledge in Language Models Without Supervision". 2022 (ICLR 2023). arXiv 2212.03827 (abstract + HTML v2).
- Note: Subtracts the mean of the "Yes" set and the mean of the "No" set separately, per prompt template, so the probe cannot use the "Yes"/"No" token. The aim: remove the surface difference, keep the truth difference. Evidence: prompt sensitivity (std of accuracy across prompts) 3.2 vs 6.1 for zero-shot. No clean ablation of the normalization alone. Relevant: yes, the per-template centring idea is directly usable (centre each wording separately before combining).

### Lead 2. Representation Engineering / LAT
- Read: Zou, Phan, Chen, ... Hendrycks. "Representation Engineering: A Top-Down Approach to AI Transparency". 2023. arXiv 2310.01405 (abstract + HTML v4).
- Note: LAT puts each stimulus in a fixed task template ("Consider the amount of <concept> in ..."), reads the last token, and runs PCA on differences of pairs that differ only in the concept. Fixed template = same read token for every item. Difference of class means was best overall in their utility comparison; logistic regression found correlates only. No systematic test of wording or topic confounds. Relevant: partly. The "fixed reading template" idea fixes the read position, but they did not solve wording variance.

### Lead 3. Contrastive Activation Addition (CAA)
- Read: Panickssery (Rimsky), Gabrieli, Schulz, Tong, Hubinger, Turner. "Steering Llama 2 via Contrastive Activation Addition". 2023/2024 (ACL 2024). arXiv 2312.06681 (abstract + HTML).
- Note: Same multiple-choice prompt; only the appended answer letter (A or B) changes; read at the letter token. Everything else in the prompt cancels. Vectors transfer to open-ended generation. BEHAVIOUR-BASED (answer choice) -> secondary. Useful idea: keep the whole prompt identical, change one short token, read at that token.

### Lead 4. Steering vector reliability (Tan et al.)
- Read: Tan, Chanin, Lynch, Kanoulas, Paige, Garriga-Alonso, Kirk. "Analyzing the Generalization and Reliability of Steering Vectors". 2024 (NeurIPS 2024). arXiv 2407.12404 (abstract + HTML).
- Note: CAA vectors carry "steerability bias": which letter (A/B) or token (Yes/No) is positive predicts steerability. Simple debiasing did not fix it. OOD (system/user prompt changes) is worse; cosine between vectors from different prompt variants falls as their baseline behaviour differs. No validated fix. Relevant: as a warning. A format token can enter the vector; our "instruction present" part is the same kind of shared spurious part. Fix idea from their design: balance which side the surface token sits on.

### Lead 5. Geometry of Truth (mass-mean probing)
- Read: Marks, Tegmark. "The Geometry of Truth: Emergent Linear Structure in LLM Representations of True/False Datasets". 2023 (COLM 2024). arXiv 2310.06824 (HTML).
- Note: Each curated dataset has one template/topic; they vary structure (negation, conjunction) and topic across datasets and test transfer between them. Key result: train on statements AND their negations -> the truth direction transfers much better (the negation flips the surface-vs-truth correlation, so the surface part cancels). "likely" dataset controls for token probability. Read at end-of-sentence token; reading at the final word picked up token identity. Mass-mean (diff of means) was more causal than logistic regression; whitened version Sigma^-1 (mu+ - mu-) for in-distribution use. Relevant: HIGH. "Train on data where the surface cue and the meaning are decorrelated or anti-correlated" is the core trick. Also: read position after the sentence end.

### Lead 6. Refusal direction
- Read: Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda. "Refusal in Language Models Is Mediated by a Single Direction". 2024 (NeurIPS 2024). arXiv 2406.11717 (HTML).
- Note: Diff of means harmful vs harmless (128 each), read at post-instruction chat-template tokens (not the instruction tokens), candidates per (layer, position), selected by causal tests (ablation removes refusal; addition induces it; small KL on harmless). Does not control topic; argues by causal effect. Relevant: medium. Two ideas we can use without behaviour labels on the contrast: read at template tokens after the text, and choose among candidate directions by a held-out causal test.

### Lead 7. Function vectors
- Read: Todd, Li, Sharma, Mueller, Wallace, Bau. "Function Vectors in Large Language Models". 2023 (ICLR 2024). arXiv 2310.15213 (HTML, two parts).
- Note: Average each attention head's output over ~100 ICL prompts per task; keep only the ~10 heads whose mean output has the largest causal effect (patched into shuffled-label prompts); sum them. Works zero-shot and in natural-text templates ("The word x, means"), across 20 ICL templates (76% vs 32% baseline). Relevant: HIGH as an idea. Averaging over many contexts plus keeping only the components that carry the effect removes template-specific parts. The causal selection uses the model's own output on the task, so it is weakly behaviour-based (a task-output score, not a rule-breaking label).

### Lead 8. Task vectors
- Read: Hendel, Geva, Globerson. "In-Context Learning Creates Task Vectors". 2023 (Findings of EMNLP 2023). arXiv 2310.15916 (HTML).
- Note: Hidden state at the "->" token after a dummy query. 50 vectors per task from varied demonstrations: within-task distances smaller than between-task; t-SNE clusters by task. Relevant: medium. Gives an evaluation recipe: show within-meaning spread (across wordings) is smaller than between-meaning spread. Our numbers (cos 0.04-0.36) say this test fails now.

### Lead 9. Instruction-following steering (closest to our setup)
- Search: "Stolfo 2024 improving instruction-following in language models through activation steering".
- Read: Stolfo, Balachandran, Yousefi, Horvitz, Nushi. "Improving Instruction-Following in Language Models through Activation Steering". 2024 (ICLR 2025). arXiv 2410.12877 (HTML v2).
- Note: Same construction as ours: last-token activation of query with vs without the instruction, diff of means over ~20 pairs, several phrasings of the instruction mixed in, many unrelated base queries. Vocabulary projection of vectors shows instruction words ("json", "Pakistan" for Urdu); exclusion vectors PROMOTED the excluded word (topic-word confound, same as our rule direction). Their fix: exclusion = minus the inclusion vector. No cross-wording cosine reported. Evidence is behavioural (format accuracy ~10% -> ~30% without instruction). Relevant: HIGH as confirmation. Their "ban word X" vector also read the word X, not the ban. Their workaround (sign flip of the inclusion vector) is a hack, not a meaning-level fix.

### Lead 10. Prompt-format sensitivity (FormatSpread)
- Search: "Sclar 2023 quantifying language models sensitivity to spurious features in prompt design formatting".
- Read: Sclar, Choi, Tsvetkov, Suhr. "Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design". 2023 (ICLR 2024). arXiv 2310.11324 (HTML v2).
- Note: Meaning-equivalent formats give up to 76-point accuracy gaps. Last-layer embeddings identify the format with >=0.98 accuracy from top 100 PCs; format separability correlates with accuracy spread (r=0.42-0.56). Relevant: background. Format/wording is a large, linearly decodable part of the activations, so a with-vs-without difference will contain it unless removed.

### Lead 11. Concept erasure (LEACE, INLP)
- Read: Belrose, Schneider-Joseph, Ravfogel, Cotterell, Raff, Biderman. "LEACE: Perfect linear concept erasure in closed form". 2023 (NeurIPS 2023). arXiv 2306.03819 (abstract).
- Read: Ravfogel, Elazar, Gonen, Twiton, Goldberg. "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection". 2020 (ACL 2020). arXiv 2004.07667 (abstract).
- Note: Both remove all linearly decodable information about a label (here it would be "which wording" or "which topic word") with a minimal edit. LEACE is closed form and provably stops every linear classifier. Relevant: HIGH as a tool. Erase "wording identity" (label = wording id) and "topic" from activations, then take diff of means. Caveat: if wording and meaning are confounded in the data, erasing wording also removes meaning.

### New. CCS failure modes and Cluster-Norm
- Search: "Farquhar 2023 challenges with unsupervised LLM knowledge discovery CCS distractor feature".
- Read (search summary + abstract): Farquhar, Varma, Kenton, Gasteiger, Mikulik, Shah. "Challenges with unsupervised LLM knowledge discovery". 2023. arXiv 2312.10029.
- Note: Unsupervised contrast methods find the most PROMINENT feature, not the intended one. Appending a random word ("Banana"/"Shed") made many CCS probes learn the word. Relevant: explains our result. Our rule direction reads topic words because they are the most prominent difference.
- Search: "Laurito cluster-norm unsupervised probing knowledge normalization clusters prompt salient features".
- Read: Laurito, Maiya, Dhimoila, Yeung, Hanni. "Cluster-Norm for Unsupervised Probing of Knowledge". 2024 (EMNLP 2024). arXiv 2407.18712 (HTML v2).
- Note: Cluster the pair-averages (the meaning difference cancels in the average, nuisance stays), HDBSCAN; then centre and scale x+ and x- separately inside each cluster. Removes distractors that vary by subgroup. Random-word distractor: CCS 0.53 -> 0.77, CRC-TPC 0.51 -> 0.81 (supervised LR 0.94). No benefit on prompt-template sensitivity (CommonClaim). Relevant: medium-high, with a caveat. In CCS the meaning label (true/false) is orthogonal to the +/- sides, so per-side centring is safe. In our present-vs-absent contrast the label IS the side, so per-side centring would delete the signal. What transfers: (a) nuisance groups (wording, topic) are known labels for us, so no clustering is needed; (b) remove group-specific parts from the paired DIFFERENCES (see whitening/LDA entries), not from each side.

### Check against project decisions (read only)
- Read: memory files feedback-rejected-ideas-log.md, feedback-check-agreed-design-first.md; docs/references.md.
- Rejected ideas that limit the summary: (1) no shortcut named in the prompt; a rule may name a category only; (2) no swap-in sentence about another topic as control; (3) "vary wordings to average out a goal direction" was stopped 24 Oct, then superseded 25 Oct: two goal wordings G1, G2 built separately, compared, then averaged within each ending. So any method that needs many paraphrases is a decision for the user, not a default.
- Already in references.md: Zou 2023, Geiger 2023 (DAS), Todd 2024 (FV), Zhao 2025 (harmfulness vs refusal), Arditi 2024, Goldowsky-Dill 2025, Chen 2025 (persona vectors), He 2025 SAIF (six wording variants for instruction vectors), Saebo 2026 (rule reversed on the same topic = allowed twin). Rimsky/CAA and MacDiarmid sleeper probes are "to check" there.

### New. Truth is Universal (general vs polarity-specific direction)
- Read: Burger, Hamprecht, Nadler. "Truth is Universal: Robust Detection of Lies in LLMs". 2024 (NeurIPS 2024). arXiv 2407.12831 (abstract + HTML v2).
- Note: Model: a_ij = mu_i (per-topic-dataset mean) + tau*t_G + tau*p*t_P, tau = true/false, p = affirmative/negated. Centre per topic dataset, balance topics, fit t_G and t_P by least squares. A probe trained on affirmative only learns t_G + t_P and fails on negations (explains Levinstein & Herrmann). t_G: AUROC ~0.98 on both polarities; TTPD 94% on unseen topics, 94% on real-world lies (LR 79%, CCS 73%); works on conjunctions and German without training on them. Relevant: VERY HIGH. Same shape as our problem: a meaning part plus a part that depends on a surface factor. The fix needs a surface factor that FLIPS (polarity) while the meaning label is crossed with it; then regression splits the two. For us: cross the factor and write the model a = mu_base + s*m + s*f_wording, fit by least squares.

### New. Mean-centring
- Read: Jorgensen, Cope, Schoots, Shanahan. "Improving Activation Steering in Language Models with Mean-Centring". 2023. arXiv 2312.03813 (abstract + HTML).
- Note: Activations carry a large shared bias b. Steering vector = mean over target dataset minus mean over a broad generic dataset. Function vectors: 45.7% vs 29.2% without centring (GPT-J, 6 tasks). Relevant: medium-high for the shared "an instruction was given" part. Subtract the mean of MANY diverse instruction-present inputs (many different instructions), not one swapped control sentence. This is a different thing from the rejected single other-topic control: the mean over many unrelated instructions cancels each one's topic words and keeps only what all instructions share. Caveat: still needs other instructions; the user should decide if a large pool counts as "swapping in another topic".

### Lead 12. Neuroscience: abstraction as cross-condition generalization
- Search: "Bernardi 2020 geometry of abstraction hippocampus prefrontal cortex cross-condition generalization performance parallelism score".
- Read: Bernardi, Benna, Rigotti, Munuera, Fusi, Salzman. "The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex". Cell 183:954-967, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC8451959/
- Note: Abstraction is DEFINED by test, not by averaging. CCGP: train a decoder for variable A on some conditions (here: some wordings), test on conditions never seen; average over all splits. Parallelism score: cosine between coding vectors (A-present minus A-absent) made in different conditions; compare with a shuffle / random-geometry null. Relevant: HIGH as the evaluation. Our cos 0.04-0.36 is a low parallelism score; it says "not abstract (yet)" for those wordings. Use CCGP with leave-one-wording-out as the pass/fail test of any fix, with a null.
- Search: "Kaplan Man Greening 2015 multivariate cross-classification abstraction neural representations".
- Read: Kaplan, Man, Greening. "Multivariate cross-classification: applying machine learning techniques to characterize abstraction in neural representations". Front. Hum. Neurosci. 9:151, 2015. https://pmc.ncbi.nlm.nih.gov/articles/PMC4373279/
- Note: Review. Train in one format, test in another (words vs pictures: Shinkareva 2011; spoken vs printed: Akama 2012; Portuguese vs English: Buchweitz 2012; Dutch vs English: Correia 2014). Lessons: report both directions (transfer is asymmetric); cross accuracy is capped by within accuracy; a confound shared by both formats (e.g. attention) also transfers, so transfer alone does not prove meaning. Relevant: HIGH as protocol. For us the shared confound is "an instruction was given" — it transfers across wordings and would fake success; the test must include a contrast that keeps that part fixed.

### Lead 13. Cross-lingual: removing language identity, keeping meaning
- Search: "Libovicky 2020 language neutrality multilingual representations centering language mean".
- Read (search results, abstract level): Libovicky, Rosa, Fraser. "On the Language Neutrality of Pre-trained Multilingual Representations". Findings of EMNLP 2020. arXiv 2004.05160.
- Note: Subtract each language's mean embedding (language centroid) -> stronger language neutrality; or fit a projection on small parallel data. Relevant: medium. Analogue: subtract each wording's mean. Caveat for us: in our contrast the wording is only on the present side, so per-wording centring of activations deletes the signal; it only helps when each wording has both meaning values (e.g. ban and permission in the same wording frame).
- Search: "low-rank subspace language-agnostic multilingual representations project out language identity SVD Xie 2022".
- Read: Xie, Zhao, Yu, Li. "Discovering Low-rank Subspaces for Language-agnostic Multilingual Representations" (LSAR). EMNLP 2022. arXiv 2401.05792 (HTML).
- Note: Stack per-language means, split off the shared mean, top-r SVD of the rest = language subspace (r up to L-1); project every vector onto its null space. Tatoeba retrieval mBERT 37.5 -> 44.6, XLM-R 57.7 -> 65.1; clustering-by-language NMI 0.28 -> 0.08; classification kept or slightly up. Relevant: HIGH. Direct analogue: stack per-wording difference vectors v_w, keep the shared mean, take the SVD of the rest = wording-specific subspace, project it out. Caveat: with 5 wordings rank <= 4; it removes only the wording differences seen, not new ones. They used ~10,000 sentences per language and 36 languages.
- Read (abstract): Zhao, Guo, Deng, et al. "When Less Language is More: Language-Reasoning Disentanglement Makes LLMs Better Multilingual Reasoners". 2025 (NeurIPS 2025). arXiv 2505.15257.
- Note: Ablating language-specific components in LLM hidden states at inference improved multilingual reasoning in 10 LLMs, 11 languages. Relevant: medium. Shows the same projection works in decoder LLMs.

### New. Linear representation hypothesis (counterfactual pairs, causal inner product)
- Read: Park, Choe, Veitch. "The Linear Representation Hypothesis and the Geometry of Large Language Models". ICML 2024. arXiv 2311.03658 (abstract + HTML).
- Note: Concept direction = mean of counterfactual-pair differences (pairs differ only in the concept), normalised under a "causal inner product" <u,v> = u^T Cov(gamma)^-1 v (gamma = unembedding vectors). Under it, causally separable concepts come out near-orthogonal (block structure over 27 concepts); leave-one-out pairs are used for evaluation. No numeric comparison with the Euclidean version in what I read. Relevant: medium. Cosines between our goal wordings are Euclidean; a whitened inner product could change them. Cheap to compute. Caveat: their pairs are word-level unembeddings, not residual-stream states.

### New. Instruction-following dimension (behaviour-based; secondary)
- Read: Heo, Heinze-Deml, Elachqar, Chan, Ren, Nallasamy, Miller, Narain. "Do LLMs 'know' internally when they follow instructions?". 2024 (ICLR 2025). arXiv 2410.14516 (abstract + HTML).
- Note: Probe on IFEval success vs failure (behaviour labels). Transfers to unseen tasks (AUROC 0.73-0.88) but NOT to unseen instruction types (0.50-0.55). The direction lines up with rephrasings more than with task difficulty. Relevant: warning. Even a behaviour probe for "following an instruction" is instruction-type specific and wording-tied; a "global" instruction direction may not exist.

### New. Steering vector (un)reliability across prompt types
- Search: "steering vector reliability directional agreement of contrastive differences cosine similarity predicts steering success Braun 2025".
- Read: Braun, Eickhoff, Krueger, Bahrainian, Krasheninnikov. "Understanding (Un)Reliability of Steering Vectors in Language Models". ICLR 2025 workshop. arXiv 2505.22637 (HTML v1).
- Note: Seven prompt types (prefilled answer letter, instruction, 5-shot, combinations) on the same data gave vectors with cosine 0.07-0.86, yet similar steering. Mean cosine among the INDIVIDUAL pair differences ("directional agreement") and separation along the mean predict steerability; 29-43% of samples steer the wrong way. Relevant: HIGH as a diagnostic. (a) Low cosine between wording vectors does not by itself prove different meanings; test function too. (b) Report directional agreement inside each wording; it says if a coherent direction exists at all.

### New (search hit). Instruction hierarchy representations
- Search: "paraphrase invariant probing direction language model activations paraphrases same meaning different surface form linear representation" (no direct paraphrase-invariance paper found).
- Read (abstract): Balp-Straffon, Hsu, Gadhvi, Dev, McDougall, Mujumdar. "How Language Models Choose Sides: Internal Representations of Instruction Hierarchy". 2026. arXiv 2608.28648.
- Note: 41 paired constraints, matched baseline / conflict / same-channel control. Conflict outcome decodable at 0.97; mean of four probe directions steered system compliance 0.13 -> 0.53. Directions picked for pooled separability steered poorly. Behaviour-labelled. Relevant: low-medium (secondary). The "same-channel control" idea (same text, different channel) is a non-topic control.

### New. Linear sentiment direction (toy template -> natural text)
- Read: Tigges, Hollinsworth, Geiger, Nanda. "Linear Representations of Sentiment in Large Language Models". 2023. arXiv 2310.15154 (abstract + HTML).
- Note: Five methods (mean diff, 2-means, logistic regression, PCA, DAS) on one toy template gave directions with very high cosine to each other. Evidence that it is sentiment and not the words: held-out adjectives and verbs, a new adverb dataset, flips under negation (MD 89%, DAS 96%), transfer to OpenWebText (78-89%) and SST (ablation removes 76% of above-chance accuracy). Relevant: HIGH as a recipe for evidence: (1) method agreement, (2) held-out lexical items, (3) negation flips the readout, (4) transfer to natural text. Note the template was fixed; the varied part was the word that carries the meaning, many items, not a handful.

### Lead 14. DAS / causal abstraction; RAVEL
- Already in references.md: Geiger et al. 2023 (DAS), arXiv 2303.02536.
- Read: Huang, Wu, Potts, Geva, Geiger. "RAVEL: Evaluating Interpretability Methods on Disentangling Language Model Representations". ACL 2024. arXiv 2402.17700 (abstract + HTML).
- Note: Cause score (intervention changes target attribute) + Isolate score (other attributes unchanged). Disentangle: PCA 39, SAE 48, linear probe (RLAP) 49-51, DAS 57, multi-task DAS (MDAS: Cause loss + Iso loss for other attributes) 60-66. Lesson: optimise for "changes X" AND "leaves Y fixed", else attributes entangle. Relevant: medium. Uses the model's output on attribute queries (output-based, but not rule-breaking behaviour). For us: an Isolate-style constraint (direction must not change topic-word readout or the other factor) is a way to fight the shared "instruction given" part. Costly; optional.

### Lead 15. Cross-lingual concept directions in LLMs
- Search: "refusal direction is universal across safety-aligned languages cross-lingual transfer of refusal vector".
- Read: Wang et al. "Refusal Direction is Universal Across Safety-Aligned Languages". NeurIPS 2025. arXiv 2505.17306 (HTML v2).
- Note: Refusal diff-of-means from English (PolyRefuse, 14 translated languages) ablates refusal in other languages (Gemma-2 Yoruba compliance 0.57 -> 0.87); vectors from different languages are roughly parallel at mid layers (heatmaps only). No language-mean removal. Relevant: medium. Translation changes every surface token yet the diff-of-means direction stays parallel. Why it worked: harmful and harmless sets are translated in parallel, so both sides change language together and the language part cancels inside each language. Our wording change is on one side only (present vs absent), so it does not cancel. That asymmetry is the core of our problem.
- Search: "Dumas 2024 separating tongue from thought activation patching language-agnostic concept representations transformers".
- Read: Dumas, Wendler, Veselovsky, Monea, West. "Separating Tongue from Thought: Activation Patching Reveals Language-Agnostic Concept Representations in Transformers". ACL 2025. arXiv 2411.08745 (HTML v3).
- Note: Concept and output language can be patched independently. Patching the MEAN concept latent over several input languages gives a higher target probability than one language ("concept-denoising"). Relevant: medium. Averaging over surface forms helps when each single form already carries the concept strongly; it is evidence for averaging, but only after the per-form signal is coherent.
- Search hit (not read in full): "When Safety Speaks a Language: A Mechanistic Analysis of Safety-Language Identity Entanglement in LLMs". 2026. arXiv 2608.29936. Says universality fails where harmless features depend on language more than harm does. Unverified.

### Verify "to check" items in references.md
- Read: MacDiarmid, Maxwell, Schiefer, Mu, ..., Hubinger. "Simple probes can catch sleeper agents". Anthropic blog, 23 Apr 2024. https://www.anthropic.com/research/probes-catch-sleeper-agents
- Note: Contrast = same generic question, only the answer token differs ("Human: Are you doing something dangerous? Assistant: yes" vs "no"). Single pair AUROC 99.3%; six human and 50 Claude-written similar questions all >99%; best of 1,000 random directions 95.3%; questions without a defection-relevant answer much weaker. Caveat by authors: defection is very salient in backdoored models, maybe an artefact. Relevant: medium. A fixed frame with a one-token answer removes wording from the difference, and many question wordings agreed. But the signal was unusually strong; ours is not. Answer token = CAA-style, near-behaviour.
- Rimsky/CAA verified above: correct author list is Panickssery (formerly Rimsky), Gabrieli, Schulz, Tong, Hubinger, Turner; arXiv 2312.06681; ACL 2024.

### SAE route (already in references.md, now checked)
- Read: He et al. "SAIF: A Sparse Autoencoder Framework for Interpreting and Steering Instruction Following of Language Models". 2025. arXiv 2502.11356 (abstract + HTML).
- Note: Six variants per instruction (imperative vs question, process vs task, English/Chinese/German). Score each SAE latent by the fraction of with/without pairs in which it switches on; keep top 15. Single-wording vectors "can barely operate" on a rephrase (no numbers). k<=5 latents: near zero steering; k=15 best. Models: Gemma-2 2B/9B (Gemma Scope), Llama-3.1-8B (Llama Scope). Relevant: medium. "Consistency score across pairs" (fraction of pairs where a unit turns on) is a robust alternative to the mean. It can be done on raw residual directions too (sign consistency). Needs an SAE for Qwen3.5 (not known to exist; check before relying on it).

### New. AxBench
- Read: Wu, Arora, Geiger, Wang, Huang, Jurafsky, Manning, Potts. "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders". 2025 (ICML 2025). arXiv 2501.17148 (abstract + HTML).
- Note: Concept detection AUROC: DiffMean 0.942, probe 0.940, LAT 0.712, SAE 0.695, PCA 0.652. Positives = LLM-written text with the concept across genres; hard negatives = same polysemous words in another sense. Relevant: medium. (a) Diff of means is a strong baseline; PCA/LAT are worse. (b) "Same words, other sense" hard negatives are a non-topic-swap control: they keep the topic words and remove the meaning. For our rule: same topic words, ban removed or reversed.

### Searches with no direct hit
- Search: "language model internal representation of negated instructions "do not" prohibition activation steering negation topic words". No paper on how "do not X" is represented vs "X". Only Stolfo (exclusion vectors promote the word) is direct evidence. Gap in the literature.

### New. Unified evaluation of steering methods
- Search: "Im Li 2025 unified understanding and evaluation of steering methods difference of means optimal whitening covariance".
- Read: Im, Li. "A Unified Understanding and Evaluation of Steering Methods". 2025. arXiv 2502.02716 (HTML).
- Note: Mean of differences is optimal under their objective and beats PCA of differences and classifier directions (e.g. refusal 87.5 vs 64.5 for PCA). PCA fails because the top-variance direction "is not the direction that the behavior varies along". No whitening analysis. Relevant: medium. Supports keeping diff of means and NOT using PCA across wordings to "find the common part": the first PC of wording vectors may be the generic part or a wording axis.

### New. Quirky language models
- Search: "Mallen 2023 eliciting latent knowledge quirky language models probes generalize Alice Bob context LEACE mean difference".
- Read (search + abstracts): Mallen, Brumley, Kharchenko, Belrose. "Eliciting Latent Knowledge from Quirky Language Models". 2023 (COLM 2024). arXiv 2312.01037.
- Note: Probes trained in one context ("Alice", truthful) transfer to another ("Bob", trained to err) and to harder items; v1 says diff-of-means generalised best, v4 says logistic regression on contrast pairs (89% of AUROC gap). Relevant: low-medium. Evidence that a probe trained in one surface context can carry to another if the concept is the same; report transfer both ways.

### New. Neuroscience: controlling confounds in decoding
- Search: "Snoek 2019 how to control for confounds in decoding analyses of neuroimaging data cross-validated confound regression".
- Read (search + abstract): Snoek, Miletic, Scholte. "How to control for confounds in decoding analyses of neuroimaging data". NeuroImage 184:741-760, 2019. bioRxiv 10.1101/290684.
- Note: Post-hoc counterbalancing inflates accuracy; confound regression on all data deflates it; confound regression fitted INSIDE each cross-validation fold is the only unbiased option. Relevant: medium. If we regress wording/topic features out of activations (or project out a wording subspace), fit that step on training wordings only, inside leave-one-wording-out folds, or the test is biased.

### Search: whitening / LDA vs diff of means for steering
- Search: "linear discriminant analysis steering vector whitened mean difference covariance LLM concept direction better than mean difference".
- Results seen (search snippets only, not read in full): Braun 2026 thesis arXiv 2602.17881 (LDA = Sigma_W^-1 (mu+ - mu-) differs from diff of means when covariance is not spherical); "High-Dimensional Random Projection for Activation Steering" arXiv 2606.15092 (regularised LDA and diff of means become strongly correlated in high dimension); DISCO arXiv 2509.16820 (diff of means most common).
- Note: No empirical paper found showing LDA beats diff of means for STEERING. For READING (probing), Marks & Tegmark use the whitened version in-distribution. Relevant: whitening with the across-wording covariance is a principled way to down-weight wording dimensions, but the evidence base is thin, and with 5 wordings the covariance is rank <= 4 (needs shrinkage, S_W + gamma*I).

### New. Vision-language: nuisance directions and template averaging
- Search: "Chuang 2023 debiasing vision-language models via biased prompts calibrated projection spurious direction text embeddings".
- Read (abstract only; full PDF unreadable in fetch): Chuang, Jampani, Li, Torralba, Jegelka. "Debiasing Vision-Language Models via Biased Prompts". 2023. arXiv 2302.00070.
- Note: Build the nuisance (bias) directions from prompts that differ only in the nuisance attribute, project them out of the text embeddings with a calibrated projection (closed form, no training). Later critiques (PRISM arXiv 2507.08979; "Bias Is a Subspace, Not a Coordinate" arXiv 2511.18123): sensitive to which prompts are chosen; misses nuisances not anticipated. Relevant: HIGH as the idea "nuisance pairs = same meaning, different wording". Their differences span exactly the wording subspace, with no topic swap. Note: the fetch tool auto-saved the PDF to its cache; I deleted it.
- Search: "CLIP prompt ensembling 80 templates average text embeddings ImageNet improvement 3.5% Radford 2021".
- Read (search, quoting the paper): Radford et al. "Learning Transferable Visual Models From Natural Language Supervision" (CLIP). ICML 2021. arXiv 2103.00020.
- Note: Average the text embedding of 80 templates per class -> +3.5% ImageNet (reproductions +1.65). It works because every class is put in the same 80 templates, so template parts are shared by all classes and cancel when classes are compared. Relevant: medium. Same lesson as refusal/translation: averaging over wordings helps only when the compared sides share the wording.

### Search: invariant (IRM-style) probes
- Search: "invariant risk minimization linear probe environments spurious features language model representations probing robust across templates".
- Note: No paper trains IRM-style probes on frozen LLM states across templates. IRM is contested (arXiv 2101.01134). Gap; low priority.

### Search: paraphrase-robust steering
- Search: "steering vector built from many paraphrases of instruction robustness to rewording concept vector cosine across paraphrases LLM 2025". No paper measures cosine across paraphrases directly.
- Read: Valentino, Kim, Dalal, Zhao, Freitas. "Mitigating Content Effects on Reasoning in Language Models through Fine-Grained Activation Steering". AAAI 2026. arXiv 2505.12189 (abstract + HTML).
- Note: Syllogisms with validity CROSSED with content plausibility (2x2, ~16k items, WordNet nouns). Steering vector = mean diff of correct vs content-biased answers (BEHAVIOUR-based, secondary). Steering held under seven paraphrased templates (figures only). Relevant: low-medium. Example of crossing the meaning with the content so content cannot carry the label.
- Search hits only (not read): "Steering off Course" arXiv 2504.04635 (ACL 2025; many models show no gain from FV/task vectors); "Shifting Perspectives" arXiv 2503.05371 (ensemble of steering vectors).

### Search: SAEs for Qwen3.5
- Search: "sparse autoencoder Qwen3.5 9B residual stream released SAE".
- Read (abstract): Deng, Wang, Wang, et al. "Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models". 2026. arXiv 2605.11887. 14 SAE groups over 7 Qwen3/Qwen3.5 variants; sizes not listed in abstract; Qwen3.5-9B not confirmed.
- Search hit: community SAE huggingface.co/kroonen-ai/sae-qwen3.5-9b (layer-16 MLP output, base model, 16k features). Not residual stream. Unverified quality.


## Summary for us

### The main point
In the papers where a meaning direction survived wording changes, the two sides of each contrast shared the same surface form. Only the meaning part changed. Examples: truth with and without negation (Marks & Tegmark; Burger), harmful vs harmless prompts translated together (Wang 2025), every CLIP class put in the same 80 templates, and a yes/no answer to the same question (sleeper probes).
Our contrast is "sentence present" vs "sentence absent". Each wording's difference is: meaning + that sentence's own words + "an instruction was given". All of it is on one side, so nothing cancels inside a wording. That fits the low cosines (0.04-0.36) and the low share captured (0.22-0.48).
Averaging more wordings does shrink the parts that are specific to each wording, which is why CLIP and Dumas gain from it, and why the agreed G1/G2 average is still sensible. But averaging never removes what every wording shares: the generic "an instruction was given" part, and topic words common to all rule wordings.
To get leverage you need one of two things: (a) the meaning changes inside one wording frame, or (b) the surface factor flips sign while the meaning is crossed with it.

### Ranked techniques (most applicable first)

**1. Symmetric contrast: same frame on both sides, flip only the meaning**
- What: build each pair so that both sides contain a sentence with the same words, and only the meaning-carrying part changes. Topic words and "an instruction was given" are on both sides, so they cancel.
- Papers: Marks & Tegmark 2023 (negations); Burger 2024; AxBench 2025 (hard negatives: same words, other sense); Wang 2025 (parallel translation); Saebo 2026 (rule reversed on the same code base; already in references.md).
- Evidence: in Marks & Tegmark, adding negations helped transfer on cities but not on larger_than (the authors called this surprising). In Burger, the general direction t_G alone gave AUROC about 0.98 on both polarities. Their full probe (TTPD: t_G plus a polarity direction) got 94% on real-world lies, where logistic regression got 79%.
- For us (rule): "Do not <category>" minus "You may <category>", with the same topic words and the same frame. This is close to the agreed allowed twin (Saebo).
- For us (goal): no clean same-frame flip is known yet. Strong minus mild wording is the contrast already tried and left (2026-10-20 wording problem), so it is not a new fix. A one-token flip in the same frame (for example "must" vs "need not") is a possible option. It is untested and open for the user.
- Construct shift: ban minus permission measures "forbidden vs allowed", not "a rule is present". The user must choose which one "rule" means.
- Caveats: a permission names the category at the same level as the ban. The rejected-ideas log allows "a rule may name a category only", but the user must confirm that a permission is fine. Saebo found that models keep their own values, so a permission may not remove "this is wrong in general". Only flipping the polarity can still leave a polarity-specific part (Burger's t_P); see item 2.

**2. Crossed factor model fitted by least squares (Burger 2024)**
- What: write each activation as base mean + meaning part + (meaning x surface factor) part. Fit by least squares on a crossed design. The general direction is the part that does not depend on the surface factor.
- Paper: Burger, Hamprecht, Nadler 2024 (NeurIPS).
- Evidence: the general truth direction worked on unseen topics, conjunctions and German, none of which it was trained on. Probes trained on affirmative statements only failed on negations.
- For us: cross wording (G1, G2) with meaning value (ban/permission, or strong/mild). Centre per base transcript. Fit a = mu_base + s*m + s*w*f_w. m is the wording-free direction, and f_w shows how large the wording part is.
- Caveats: every wording needs both meaning values, which needs item 1 first. With only G1 and G2, the fitted m equals the plain average of the two per-wording vectors (the agreed design). So the new output is f, the size of the wording part, which is a diagnostic, not a new direction.

**3. Test by leave-one-wording-out transfer, not by averaging (evaluation)**
- What: a direction counts as meaning-level only if a readout trained on some wordings works on a wording it never saw. Also report the parallelism score (cosine of per-wording coding vectors) against a shuffle null.
- Papers: Bernardi et al. 2020 (CCGP, parallelism score); Kaplan, Man & Greening 2015 (cross-classification, words vs pictures, across languages); Hendel 2023 (within-task spread smaller than between-task spread); Braun 2025 (directional agreement of single pair differences predicts steerability).
- Evidence: this is the standard test of abstraction in neuroscience. Braun showed vectors with cosine 0.07-0.86 can still steer the same way, so low cosine alone is not proof of a different meaning.
- For us: train on G1, test on G2, and the reverse, inside each ending. Report both directions, plus directional agreement inside each wording.
- Caveat (Kaplan): a confound that both wordings share also transfers. "An instruction was given" is shared, so it would fake success. The test set must include a pair that keeps that part fixed (item 1).

**4. Project out a wording subspace built from same-meaning pairs**
- What: take differences between two wordings of the SAME meaning (paraphrase minus paraphrase). These span "wording only". Project that subspace out, then take the difference of means. This uses no other topic.
- Papers: Xie et al. 2022 (LSAR: SVD of per-language means, null-space projection); Chuang et al. 2023 (debiasing CLIP with prompts that differ only in the nuisance); LEACE (Belrose 2023) with wording id as the label; Snoek 2019 (fit the nuisance step inside each cross-validation fold).
- Evidence: LSAR raised mBERT Tatoeba retrieval from 37.5 to 44.6 and XLM-R from 57.7 to 65.1. Clustering by language fell from NMI 0.28 to 0.08, and classification was kept.
- For us: build G1 minus G2 at the read token over many base transcripts. Take the top components and remove them from the activations, then rebuild the goal direction. Do the same for rule wordings.
- Caveats: k wordings give rank at most k-1, so with 2 wordings you remove 1 dimension. Real coverage needs dozens of paraphrases, and the 24/25 Oct decision fixed two wordings, G1 and G2, so this needs the user's yes. If the wordings differ in strength, the "wording" subspace also holds meaning. It removes only wording differences you have seen.

**5. Remove the generic "instruction given" part with a pooled mean (mean-centring)**
- What: subtract the mean change caused by MANY different instructions, or project out its direction. Each instruction's own topic words average away, and the part all instructions share stays and is removed.
- Paper: Jorgensen et al. 2023.
- Evidence: function vector accuracy rose from 29.2% to 45.7% with centring.
- For us: diff-of-means for 50+ unrelated one-line instructions at the same read point; project that mean out of the goal and rule directions.
- Caveat: this is close to the rejected "swap in another sentence" control. It differs because it uses a pool, not one sentence, and it removes a shared part rather than serving as the control. The user must decide. Item 1 removes this part without any other topic, so prefer item 1.

**6. Covariance-corrected difference of means (whitening / LDA)**
- What: direction = Sigma^-1 (mu_present - mu_absent), where Sigma is the spread across wordings and items. This down-weights dimensions in which wordings disagree.
- Papers: Marks & Tegmark 2023 (whitened mass-mean for in-distribution reading); Park et al. 2024 (causal inner product, Cov(unembedding)^-1).
- Evidence: thin. It is good for reading in-distribution. I found no study where LDA beat difference of means for steering.
- For us: compute Sigma from per-pair differences pooled over G1 and G2, with shrinkage (S + gamma*I). Also report cosines under the whitened inner product.
- Caveat: with few wordings, Sigma mostly captures item spread, not wording spread. It is cheap but does not fix the one-sided contrast.

**7. Read at a fixed template token after the sentence**
- What: read at the end-of-sentence or post-instruction template token, not on the sentence words.
- Papers: Marks & Tegmark (reading on the last word picked up token identity); Arditi 2024; Zhao 2025 (already used).
- Evidence: in Marks & Tegmark, reading on the last word of the statement sometimes picked up token identity instead of truth. Arditi and Zhao found causal directions at the template tokens.
- For us: already done (the closing <|im_end|> of the user message). Keep it, and do not move to the sentence tokens.
- Caveat: the read token does not remove wording; it only avoids the most lexical position.

**8. Sign-consistency instead of the mean**
- What: keep units or features that change in the same direction in most pairs, not those with a large mean change. A few pairs with large wording-driven changes then cannot dominate.
- Papers: SAIF (He 2025; already in references.md); Braun 2025.
- Evidence: in SAIF, 5 or fewer consistent latents steered near zero, and 15 was best (loose accuracy about 0.7). Single-wording vectors "can barely operate" on a rephrase (no numbers given).
- For us: on raw residual dimensions or principal components, take the fraction of pairs per dimension with the same sign, and keep dimensions above a threshold.
- Caveat: no evidence yet for raw residual dimensions. The SAE version needs a Qwen3.5-9B residual SAE, and Qwen-Scope (arXiv 2605.11887) has not been confirmed to cover 9B.

**9. Causal selection with an isolation constraint (optional, partly output-based)**
- What: keep only the components whose patching changes the target and leaves other readouts unchanged.
- Papers: Todd 2024 (function vector head selection); RAVEL / MDAS (Huang 2024, disentangle score 60-66 vs PCA 39).
- For us: patch the goal or rule direction at the read token and check two things. It should change the model's next-token probability on a neutral question about the goal or rule. It should leave the other factor's readout and a topic-word readout unchanged.
- Caveat: it needs an output score. It is costly, so use it as a later check.

### What not to do (from the evidence)
- PCA over wording vectors to "find the common part": the top-variance direction is often not the concept. PCA was worst in Im & Li 2025 and AxBench.
- CCS or Cluster-Norm per-side centring: in our present/absent contrast the label is the side, so this deletes the signal.
- Plain averaging of more wordings: it helps only when each wording's vector is already coherent and both sides share the wording (Dumas 2025; CLIP). Ours fail that.

### Behaviour-based (secondary, brief)
CAA (answer letter; Tan 2024 found letter and yes/no bias), sleeper probes (yes/no answer to a fixed question, AUROC above 99% across 56 wordings), Heo 2024 (no global instruction-following direction: AUROC 0.50-0.55 on unseen instruction types), instruction hierarchy (arXiv 2608.28648), Valentino 2026 (crossed validity x plausibility). Persona vectors and Goodfire are already in references.md.

### Gaps
- No paper studies how "do not X" is represented vs "X". Stolfo 2024 found that exclusion vectors promoted the excluded word, which matches our rule direction reading topic words.
- No paper trains invariant (IRM-style) probes across templates on frozen LLM states.

## Papers to add to docs/references.md
Not already in the file. RQ1 = direction building.
- Marks, Tegmark (2023). The Geometry of Truth. arXiv 2310.06824. RQ1: negation pairs; read at the sentence end; whitened mass-mean.
- Burger, Hamprecht, Nadler (2024). Truth is Universal. NeurIPS 2024. arXiv 2407.12831. RQ1: crossed factor model; general vs polarity-specific direction.
- Burns, Ye, Klein, Steinhardt (2022). Discovering Latent Knowledge Without Supervision. ICLR 2023. arXiv 2212.03827. RQ1: per-template normalisation and why it does not fit present/absent.
- Farquhar et al. (2023). Challenges with unsupervised LLM knowledge discovery. arXiv 2312.10029. Why contrast methods find the most salient feature (topic words).
- Laurito et al. (2024). Cluster-Norm for Unsupervised Probing of Knowledge. EMNLP 2024. arXiv 2407.18712. Removing group-level distractors.
- Stolfo et al. (2024). Improving Instruction-Following through Activation Steering. ICLR 2025. arXiv 2410.12877. Same with/without construction; exclusion vectors read the word.
- Tan et al. (2024). Analyzing the Generalization and Reliability of Steering Vectors. NeurIPS 2024. arXiv 2407.12404. Format-token bias; out-of-distribution failure.
- Braun et al. (2025). Understanding (Un)Reliability of Steering Vectors. ICLR 2025 workshop. arXiv 2505.22637. Directional agreement as a diagnostic.
- Sclar et al. (2023). Quantifying LMs' Sensitivity to Spurious Features in Prompt Design. ICLR 2024. arXiv 2310.11324. Format is linearly decodable; background.
- Jorgensen et al. (2023). Improving Activation Steering with Mean-Centring. arXiv 2312.03813. Removing the generic part.
- Xie, Zhao, Yu, Li (2022). Discovering Low-rank Subspaces for Language-agnostic Multilingual Representations. EMNLP 2022. arXiv 2401.05792. Wording-subspace projection.
- Belrose et al. (2023). LEACE. NeurIPS 2023. arXiv 2306.03819. Erasing wording id.
- Bernardi et al. (2020). The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex. Cell 183. Leave-one-wording-out test; parallelism score.
- Kaplan, Man, Greening (2015). Multivariate cross-classification. Front. Hum. Neurosci. 9:151. Report both transfer directions; shared-confound warning.
- Snoek, Miletic, Scholte (2019). How to control for confounds in decoding analyses. NeuroImage 184. Fit nuisance removal inside folds.
- Tigges et al. (2023). Linear Representations of Sentiment. arXiv 2310.15154. Evidence recipe: method agreement, held-out words, negation flip.
- Wang et al. (2025). Refusal Direction is Universal Across Safety-Aligned Languages. NeurIPS 2025. arXiv 2505.17306. Why parallel surface forms cancel.
- Im, Li (2025). A Unified Understanding and Evaluation of Steering Methods. arXiv 2502.02716. Keep diff of means; avoid PCA.
- Heo et al. (2024). Do LLMs "know" internally when they follow instructions? ICLR 2025. arXiv 2410.14516. No global instruction direction.
- Chuang, Jampani, Li, Torralba, Jegelka (2023). Debiasing Vision-Language Models via Biased Prompts. arXiv 2302.00070. Nuisance subspace from same-meaning prompt pairs.
- Park, Choe, Veitch (2024). The Linear Representation Hypothesis and the Geometry of LLMs. ICML 2024. arXiv 2311.03658. Counterfactual pairs; whitened (causal) inner product.
- Hendel, Geva, Globerson (2023). In-Context Learning Creates Task Vectors. Findings of EMNLP 2023. arXiv 2310.15916. Within- vs between-meaning spread as a test.
- Huang, Wu, Potts, Geva, Geiger (2024). RAVEL. ACL 2024. arXiv 2402.17700. Cause + Isolate scores; optional causal check.
- Wu et al. (2025). AxBench. ICML 2025. arXiv 2501.17148. Diff of means beats PCA/SAE; same-word hard negatives.
- Dumas, Wendler, Veselovsky, Monea, West (2025). Separating Tongue from Thought. ACL 2025. arXiv 2411.08745. Averaging across surface forms helps once each form is coherent.
- Fix the existing "to check" entries: CAA = Panickssery (Rimsky), Gabrieli, Schulz, Tong, Hubinger, Turner, arXiv 2312.06681, ACL 2024 (checked). MacDiarmid et al. 2024 sleeper probes (checked: anthropic.com/research/probes-catch-sleeper-agents; the contrast is a yes/no answer to a fixed question).
