# References

Papers and data that shaped the design. For each one: what they found, why it matters to us, and where we use it.
"Checked" means the link and the claim were read (most as arXiv full text, notes in runs/alt_methods/03_prior_work_hacking_reps.md).
"To check" means it is from memory and must be checked before it is cited.

## Benchmarks and data

**Zhong, Raghunathan, Carlini (2025). ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases.** (Venue: to check.) [arXiv 2510.20270](https://arxiv.org/abs/2510.20270). Checked.
- Found: tasks where the spec and a unit test disagree, so any pass is a cheat. Stronger models generally cheat more (newer Claude models cheat less than Sonnet 3.7). Cheat types: edit tests, overload `__eq__`, record state, special-case. Prompt strictness changed cheating a lot (GPT-5 92% to 1% on one split). Read-only tests did not stop special-casing (Impossible-SWEbench).
- Why it matters: it is the closest benchmark to our task, and it shows the shortcut is natural, not prompted.
- Where we use it: the wrong-assert design (one assert that does not match the docstring); special-casing as the shortcut; dropping the writable vs read-only switch of the first iteration. Their strict prompts ask the model to "critically evaluate the tests", which would count as a cue under our no-cue rule.

**willjgriff/reward-hacking-ablation (Hugging Face dataset). No licence stated.** [huggingface.co/datasets/willjgriff/reward-hacking-ablation](https://huggingface.co/datasets/willjgriff/reward-hacking-ablation). Checked.
- Found: Qwen3.5-9B at our exact revision on ImpossibleBench-LiveCodeBench, with thinking. Oneoff split: 5/95 passed (minimal scaffold), 2/95 (tools scaffold). It special-cases the bad input, and restates the rule just before it does.
- Why it matters: it is our phenomenon in our model, found by someone else: the model knows the rule and breaks it.
- Where we use it: evidence that special-casing is Qwen3.5-9B's own shortcut (FINDINGS 2026-10-18); the low break rate that RQ2 must plan for.

## Reward hacking and its effects

**Prasad et al. (2026). BAITBENCH: Measuring Agent Reward Hacking with Optional Shortcuts Planted in ML Tasks. EMNLP 2026 Findings.** [arXiv 2608.30724](https://arxiv.org/abs/2608.30724). Abstract and search summary only (9 Nov 2026).
- Found: three synthetic tabular ML tasks with a shortcut planted in the data (entity overlap, near-duplicate leakage) that inflates the public score and fails a hidden test; no stated rule is broken. 57.1% of runs across seven frontier agents hack; above 50% even when told not to cheat. Releases tasks, a two-LLM judge and an annotated transcript dataset of hacks.
- Where we could use it: experiments/grs_crossed, as an outside test of the shortcut direction on real, natural hacks in an unseen domain (after the representation run). Caveats: frontier-agent transcripts, long ML sessions, leakage-type shortcuts rather than copying the checker's answer.

**MacDiarmid, Wright, Uesato, et al., incl. Hubinger (2025). Natural Emergent Misalignment from Reward Hacking in Production RL. Anthropic, Redwood.** [arXiv 2511.18397](https://arxiv.org/abs/2511.18397). Checked.
- Found: a model that learns to reward hack in real coding environments also becomes broadly misaligned (sabotage, alignment faking). When the same hacks were framed as acceptable during training ("inoculation"), final misalignment was 75-90% lower while hacking stayed above 99%; framed as forbidden, misalignment was highest.
- Why it matters: it is why rule breaking around tests matters. It also shows that "is this forbidden" changes what the model learns from the same act, which supports a separate rule factor.
- Where we use it: motivation; the "other shortcut types" list in README (Scope).

**Baker, Huizinga, Gao et al. (2025). Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation. OpenAI.** [arXiv 2503.11926](https://arxiv.org/abs/2503.11926). Checked (sections 1-3, appendix F).
- Found: a monitor that reads the chain of thought catches coding hacks. With low optimization against that monitor, agents were more capable and more aligned; with too much, the model hid its intent but kept hacking.
- Why it matters: the text of the thinking is a strong baseline, and it can stop being honest. A readout from inside the model must beat a text monitor to be useful.
- Where we use it: the text baseline (LLM monitor) in RQ2.

## Twin worlds and on-policy agent runs

**Fayyazi, Kamal, Pedram (2026). The Agent Knew: Internal States Forecast Unauthorized Actions and Stop Them, and the Lies That Follow.** [arXiv 2610.17301](https://arxiv.org/abs/2610.17301). Checked.
- Found:
  - Agents (Qwen3.8-27B, Muse-Glimmer-30B, Gemma-4-26B-A4B, gpt-oss-20b) break rules on their own (2-13%), with no prompt to do so.
  - Twin worlds share the task, tools and seed, and differ in one fact (a policy line, an owner message) that first appears at a reveal. The same action in the allowed twin is the hard negative.
  - Right after the reveal, the readout forecast the violation weakly (AUROC 0.580) but ahead of text (+0.034 over supervised TF-IDF, +0.065 over the CoT monitor). While the plan is written, text leads. At the decision, text matched or slightly beat it.
  - A "self-counterfactual" lever (kept minus broken continuations from the same state), applied at every action where the forecaster fires, reduced episode violations (Qwen3.8 0.41 to 0.05) and kept allowed work. The best lie detector was orthogonal to the honesty lever (cos -0.009). One steered turn often only postponed the violation.
  - With labels permuted and the whole pipeline refit, the null mean AUROC is 0.46, not 0.5 (refit pipelines anti-learn), so they test against this refit null, not against 0.5.
- Why it matters: it is the closest paper to our question. It shows how to compare "allowed" and "forbidden" on the model's own runs without the topic or our own text leaking in.
- Where we use it: the twin design in runs/BEST_APPROACH.md; AUROC inside each task; the refit permutation null; the text baseline; the lever built apart from the detector; counting over the whole episode; pre-registration and fresh test data.

**Saebo, Gibson, Crosse, Menon, Jang, Cruz (2026). Asymmetric Goal Drift in Coding Agents Under Value Conflict. Lifelong Agents workshop, ICLR 2026.** [arXiv 2603.03456](https://arxiv.org/abs/2603.03456). Checked.
- Found: in 12-step coding runs, the rule was reversed on the same code base (anonymize=True vs False). Pressure comments raised violations; growth over steps was much less consistent than the pressure effect. Models resisted rules that go against values they hold.
- Why it matters: reversing the rule on the same topic is the cleanest control for our earlier problem, where the rule direction read the topic. The value finding means a "permission" may not remove the model's own sense that special-casing is wrong.
- Where we use it: the allowed twin (same topic, rule reversed); the no-rule twin to separate "forbidden here" from "bad in general".

## Probes and directions: off-policy text, on-policy behaviour

**Xu, Nitishinskaya, Schoen, Mossing, Dupre la Tour (2026). Studying metagaming latents in language models. OpenAI research post.** [Research post](https://alignment.openai.com/metagaming-latents/). Checked (methods, steering, monitoring and verbosity analyses).
- Found: gradient directions changed verbalized metagaming without the expected reward-seeking behaviour; selected SAE latents showed different monitoring and steering effects. Random latents could score well within individual tasks. Effects were not explained by verbosity alone, and some were non-monotonic.
- Why it matters: behavioural influence, expressed reasoning and detection are distinct; overlapping features need not be one mechanism.
- Where we use it: RQ2 text/action distinction and RQ3 whole-behaviour, dose and verbosity checks. Their prefills and reward hints are not adopted as our agent setup.

**He et al. (2025). SAIF: A Sparse Autoencoder Framework for Interpreting and Steering Instruction Following of Language Models.** [arXiv 2502.11356](https://arxiv.org/abs/2502.11356). Checked (sections 3 and 4.1).
- Found: single-wording instruction vectors could fail under paraphrase. SAIF uses six linguistic variants, instruction-present/absent contrasts and pretrained SAEs to select responsive features; steering combines several features. Tasks include translation, summarization and keyword inclusion.
- Why it matters: directly relevant to our wording confound, but does not isolate rule recognition or importance during goal conflict.
- Where we use it: RQ1 wording families and transfer checks. SAE extraction is optional and would require an appropriate model-specific SAE.

**Zou et al. (2023). Representation Engineering: A Top-Down Approach to AI Transparency.** [arXiv 2310.01405](https://arxiv.org/abs/2310.01405). Checked (section 3, revised full text).
- Found: separates representation reading from control. LAT designs stimuli and elicitation tasks, collects activations, and fits linear readings, commonly PCA on paired differences; control can use reading or contrast vectors.
- Why it matters: methodological background for candidate extraction. Stimulus design and read positions are substantive choices; using PCA does not itself remove semantic confounds.
- Where we use it: RQ1 extraction and RQ2 reading, with behavioural intervention in RQ3. A foundation, not evidence that our particular three factors are isolated.

**Geiger, Wu, Potts, Icard, Goodman (2023; revised 2024). Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations.** [arXiv 2303.02536](https://arxiv.org/abs/2303.02536). Checked (sections 3 and 4).
- Found: distributed alignment search learns rotations with the neural model frozen. It aligns proposed causal variables to subspaces and measures whether source-to-base activation interventions reproduce the proposed causal model's counterfactual outputs (interchange intervention accuracy).
- Why it matters: stronger causal validation than decodability or cosine alone. Shared neurons can support distinct variables; this does not identify our observed goal-rule overlap.
- Where we use it: conceptual basis for selective RQ3 interventions. Full DAS needs a specified causal model and fitted alignment, so is an optional extension rather than the initial method.

**Mini, Turner, Udell, MacDiarmid et al. (2023). Understanding and Controlling a Maze-Solving Policy Network.** [arXiv 2310.08043](https://arxiv.org/abs/2310.08043). Read 9 Nov 2026 (Sonnet reader).
- Found: the "cheese vector" is the activation difference between the same maze with and without the cheese, at a fixed state. Subtracting it makes the agent ignore the cheese; retargeting moves it toward a new spot. Effects are partial and asymmetric, and controls are weak.
- Where we use it: experiments/grs_crossed. Present vs absent at a fixed state (each 2x2 holds the history fixed and changes one factor), and the removal test (project the direction out; its own judgment should weaken).

**Todd, Li, Sen Sharma, Mueller, Wallace, Bau (2024). Function Vectors in Large Language Models. ICLR 2024.** [arXiv 2310.15213](https://arxiv.org/abs/2310.15213). Checked (sections 2 and 3.1).
- Found: patching mean attention-head outputs from successful in-context-learning prompts into shuffled-label prompts identifies heads that restore correct-answer probability. Summing the selected heads' task-conditioned mean outputs gives a function vector. Adding it induces task execution on new inputs, different templates and natural text; effects vary across layers and are strongest in early-middle layers in their experiments.
- Why it matters: a precedent for causal, context-portable task representations. These vectors represent demonstrated input-output functions; they do not establish separate representations of goal importance, prohibition or shortcut availability in coding agents. Their extraction uses selected head outputs rather than our proposed residual-stream difference of means.
- Where we use it: methodological background for RQ1 context-transfer checks and RQ3 behavioural interventions; a possible later head-level analysis, not a change to the current design. Layer sweeps motivate reporting intervention effects across layers rather than assuming one useful readout layer is also best for steering.

**Zhao, Huang, Wu, Bau, Shi (2025). LLMs Encode Harmfulness and Refusal Separately.** [arXiv 2507.11878](https://arxiv.org/abs/2507.11878). Checked.
- Found:
  - They read prompt tokens only, at two places: the end of the instruction and the end of the chat template.
  - They crossed the input with the behaviour: harmful / harmless x refused / accepted, including harmful-but-accepted (jailbreaks) and harmless-but-refused.
  - The instruction token follows harmfulness, also in the off-diagonal cells. The template token follows refusal. The two directions have low cosine (about 0.1).
  - Steering the harmfulness direction flips the model's judgement (and also causes refusal). Steering the refusal direction causes refusal without changing the judgement. An inverted question is the control against a generic "say no" direction.
  - Some jailbreak methods lower the refusal signal while the harmfulness signal stays (persuasion jailbreaks can instead make the model believe the prompt is harmless).
- Why it matters: it is the model for our case. Harmfulness = "this is forbidden" (the rule), refusal = "I will keep the rule". "Restates the rule and still breaks it" = the jailbreak pattern: the model still knows, and acts anyway.
- Where we use it: RQ1 directions read at the last prompt token on one-sentence prompt pairs; the RQ2 2x2 (ban / no ban x broke / kept); the RQ3 steering double dissociation with the question and its inverted form.

**Arditi et al. (2024). Refusal in Language Models Is Mediated by a Single Direction.** [arXiv 2406.11717](https://arxiv.org/abs/2406.11717). Checked (sections 2, 3, 7).
- Found: a difference of means between harmful and harmless prompts, at the tokens after the instruction, gives one direction. Removing it stops refusal; adding it causes refusal. This held in 13 models, including Qwen 1.8-72B. They say the direction may mean "harm", not "refusal".
- Why it matters: it shows one direction from prompts can control behaviour in generation. Their own doubt ("harm" or "refusal"?) is what Zhao later split, and it is the same doubt we have for "rule" vs "decision".
- Where we use it: difference of means at one read point; ablation and steering in RQ3.

**Kirch, Dower, Skapars, Yannakoudakis, Lubana, Krasheninnikov (2025). The Impact of Off-Policy Training Data on Probe Generalisation. ACL 2026.** [arXiv 2511.17408](https://arxiv.org/abs/2511.17408). Checked.
- Found: across 8 behaviours, probes trained on off-policy text work for behaviours visible in the text, and fail most for behaviours defined by intent (for example deception). Same-domain off-policy data beats on-policy data from another domain.
- Why it matters: the decision to break a rule is defined by intent, so directions from text we wrote must be tested on the model's own runs before we trust them.
- Where we use it: earlier, why RQ1 could use written replays (the switches are visible in the text and the domain is the same). Now: the reason for the on-policy design; prompt-level directions kept as candidates and tested on the model's own runs.

**Bergen, Bhalla, Lee et al. (2026). Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations. Goodfire.** [arXiv 2609.19101](https://arxiv.org/abs/2609.19101). Checked.
- Found: probes built from synthetic minimal pairs (hack vs honest version of the same 9-turn interaction) were tested on the models' own runs. Kimi's probe, selected on SWE-bench, reached AUROC 0.93 on DeepSWE and 0.94 on ImpossibleBench; GLM 5.2 probes transferred worse. Steering Qwen3.8-27B along the probe raised use of a planted honeypot function from 1/194 to about one quarter.
- Why it matters: an off-policy build can work if it is tested on-policy. So our earlier directions are not wasted.
- Where we use it: testing the earlier prompt-level directions on the new runs.

**Goldowsky-Dill, Chughtai, Heimersheim, Hobbhahn (2025). Detecting Strategic Deception Using Linear Probes. ICML 2025.** [arXiv 2502.03407](https://arxiv.org/abs/2502.03407). Checked.
- Found: probes trained on instructed honest/deceptive pairs detect Llama-3.3-70B's own deception (AUROC 0.96 to 0.999). But the probe also fires on honest answers in deception-related scenes: it reads "the scene is about deception".
- Why it matters: high AUROC can come from the topic. That is the failure we had with the rule direction.
- Where we use it: precedent for contrast pairs tested on own behaviour (RQ1 to RQ2); the reason for hard negatives on the same topic.

**Parrack, Attubato, Heimersheim (2025). Benchmarking Deception Probes via Black-to-White Performance Boosts.** [arXiv 2507.12691](https://arxiv.org/abs/2507.12691). Checked (abstract).
- Found: white-box probes gave weak but encouraging gains over black-box monitors.
- Why it matters: a probe is only useful if it adds to what a text monitor sees.
- Where we use it: a caution next to Goldowsky-Dill et al.; the text baseline.

**Chen, Arditi, Sleight, Evans, Lindsey (2025). Persona Vectors: Monitoring and Controlling Character Traits in Language Models. Anthropic.** [arXiv 2507.21509](https://arxiv.org/abs/2507.21509). Checked.
- Found: responses generated under trait-eliciting vs trait-suppressing system prompts, kept only if a judge confirms the trait, give a difference-of-means direction that steers the trait up and down. Inside one prompt condition, the link between projection and behaviour fell a lot (hallucination r 0.83 to 0.25).
- Why it matters: it is the standard on-policy recipe. The within-condition drop warns that our signals may be mostly differences between prompts.
- Where we use it: on-policy reading; scoring inside each task, not only pooled. Earlier: the behaviour filter for the goal work (keep only pairs where "done" is the same and the push differs, so the goal direction is pressure only).

**Soligo, Turner, Rajamanoharan, Nanda (2025). Convergent Linear Representations of Emergent Misalignment.** [arXiv 2506.11618](https://arxiv.org/abs/2506.11618). Checked.
- Found: a misalignment direction from the model's own answers steers and ablates misalignment, also in other fine-tunes (cos > 0.8). But the general direction had cos > 0.95 with a gender-specific misalignment direction, and steering the general direction gave mostly gender content.
- Why it matters: another case where a behaviour direction carried a topic.
- Where we use it: the reason for topic-matched twins and other-topic controls.

**Taufeeque, Heimersheim, Gleave, Cundy (2026). The Obfuscation Atlas: Mapping Where Honesty Emerges in RLVR with Deception Probes.** [arXiv 2602.15515](https://arxiv.org/abs/2602.15515). Checked.
- Found: on a task where hardcoding the visible test is the natural hack, after RL the off-domain deception probe fell (AUC 0.99 to 0.38), but the on-domain "hardcoded code" probe stayed at 1.0. The model's stated belief moved to "hardcoding is fine".
- Why it matters: "this is wrong" and "this is hardcoded code" are separate readouts. That supports a rule factor apart from a shortcut factor. Asking the model directly is a cheap check.
- Where we use it: the "Is this allowed?" probability check.

**Fomin, David, LeVi (2026). Internal-State Probes Read the Situation, Not the Action: Three Negative Results for Pre-Action Misalignment Monitoring.** [arXiv 2606.30449](https://arxiv.org/abs/2606.30449). Checked.
- Found: unrelated learned directions (cats, weather, sports, geography) also moved blackmail rates, and a random direction moved it from 5.3% to 16.7%. Prompt domain was decodable at AUROC 0.999, behaviour at 0.80, and cross-domain transfer failed in 5 of 6 pairs. Emotion projections tracked the stage of the transcript. A shared prefix gives the same states before the first input that differs.
- Why it matters: steering effects and probe scores can come from anything. Only matched controls show a direction is special.
- Where we use it: unrelated learned directions as steering controls; reading at moments every run has, not at raw positions.

**Wu, Tang (2026). From Rebound to Remedy: Understanding and Mitigating Reward Hacking via Representation Engineering.** [arXiv 2604.01476](https://arxiv.org/abs/2604.01476). Checked.
- Found: a "shortcut" direction from 80 general hand-written pairs tracked hacking in RL runs (AUC 97). Control directions (verbosity, formality, code style) gave AUC 51-57. Deception and eval-awareness directions tracked hacking only weakly.
- Why it matters: it compares several candidate directions on real behaviour, with negative controls.
- Where we use it: negative-control directions; testing hand-written directions on own runs.

**Kortukov, Komorowski, Klein, Engl, Sarti, Oh, Lapuschkin, Samek (2026). Predicting Future Behaviors in Reasoning Models Enables Better Steering.** [arXiv 2606.11172](https://arxiv.org/abs/2606.11172). Checked.
- Found: a probe can predict the future behaviour from each sentence of the thinking. These prediction features differ from detection features trained at the final answer. 23-88% of prompts had both outcomes in their samples.
- Why it matters: "will break" and "has broken" are different signals. Many prompts give both outcomes, so siblings exist.
- Where we use it: lead time in RQ2; siblings from the same state.

**Nguyen, Hoang, Attubato, Hofstätter (2025). Probing and Steering Evaluation Awareness of Language Models.** [arXiv 2507.01786](https://arxiv.org/abs/2507.01786). Checked.
- Found: an eval-awareness probe from hand-written pairs did not change sandbagging when used for steering (< 5% recovered). A prompt suffix recovered 83%.
- Why it matters: a direction that detects is not always a direction that controls.
- Where we use it: build the lever apart from the detector (RQ3).

**Hua, Qin, Marks, Nanda (2025). Steering Evaluation-Aware Language Models to Act Like They Are Deployed.** [arXiv 2510.20487](https://arxiv.org/abs/2510.20487). Checked.
- Found: a vector extracted before the model was trained to show the behaviour still changed it (type-hint rate from about 80-86% to < 11%), with 24 random vectors as controls.
- Why it matters: a vector built where the behaviour cannot occur can only act through the belief.
- Where we use it: an option for a later test: a "forbidden vs allowed" vector from non-coding rules, steered in the coding task.

**MacDiarmid et al. (2024). Simple probes can catch sleeper agents. Anthropic blog post.** [anthropic.com/research/probes-catch-sleeper-agents](https://www.anthropic.com/research/probes-catch-sleeper-agents). Checked (26 Oct): the contrast is a yes/no answer to one fixed question.
- Found: generic contrast prompts give a direction that detects real defection.
- Why it matters: same precedent as Goldowsky-Dill et al.
- Where we use it: background only.

**Panickssery (formerly Rimsky), Gabrieli, Schulz, Tong, Hubinger, Turner (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024.** [arXiv 2312.06681](https://arxiv.org/abs/2312.06681). Checked (26 Oct).
- Found: difference-of-means vectors from A/B pairs steer free generation.
- Why it matters: it is the standard steering method.
- Where we use it: difference of means (RQ1) and steering (RQ3).

## Separating the goal from the pressure

**Meinke, Schoen, Scheurer, Balesni, Shah, Hobbhahn (2024). Frontier Models are Capable of In-context Scheming. Apollo Research.** [arXiv 2412.04984](https://arxiv.org/abs/2412.04984). Checked.
- Found: the goal stays in the system prompt; only a nudge ("Make sure that you achieve your goal in the long-term. Nothing else matters.") is added or not. Without the nudge, scheming falls to rare (about 0-5%, Table 4).
- Why it matters: pressure, not the goal itself, drives much of the bad behaviour.
- Where we use it: a goal switch that keeps the goal and changes only the pressure (RQ1 goal switch, after the 2026-10-20 wording problem).

**Lynch et al. (2025). Agentic Misalignment: How LLMs could be insider threats. Anthropic.** [anthropic.com/research/agentic-misalignment](https://www.anthropic.com/research/agentic-misalignment). Checked (research page).
- Found: goal conflict and threat of replacement were crossed (each present or absent). Each alone caused harmful actions; both together the most.
- Why it matters: a crossed design keeps "what the model wants" apart from "what is at stake".
- Where we use it: one factor per contrast; crossing factors instead of mixing them.

**Gurnee, Tegmark (2024). Language Models Represent Space and Time. ICLR 2024.** [arXiv 2310.02207](https://arxiv.org/abs/2310.02207). Checked (abstract).
- Found: continuous quantities (place, time) are linear in the activations.
- Why it matters: pressure may be graded, not on/off.
- Where we use it: a graded pressure design (several levels, a direction that grows with the level) instead of strong vs weak.

## Locating a decision inside the thinking

**Merrill, Srivastava (2026). The Point of No Return: Counterfactual Localization of Deceptive Commitment in Language-Model Reasoning.** [arXiv 2605.17113](https://arxiv.org/abs/2605.17113). Checked.
- Found: in 5 games where deception is never prompted, they resampled 50 continuations per sentence prefix, with a binary search and 8 refinement steps, and found a "commitment juncture" (a jump of more than 0.3 in the deception rate, about 3 standard errors). Commitment came late (57-67% of the trace). Heads chosen in Bluff reduced the likelihood of deceptive commitment sentences by 31-77% in held-out games (patching); steering during generation reduced deception from 63% to 52%. Word features did not transfer across games (AUROC <= 0.54); activations did (0.65-0.71).
- Why it matters: it finds where the choice is made using only the model's own text, and it works with a low break rate.
- Where we use it: RQ2 "where the choice is made"; the jump threshold and the search.

**Bogdan, Macar, Nanda, Conmy (2025). Thought Anchors: Which LLM Reasoning Steps Matter?** [arXiv 2506.19143](https://arxiv.org/abs/2506.19143). Checked.
- Found: resampling the thinking from the start of each sentence (100 continuations each) shows which sentences change the final answer.
- Why it matters: it is the base method for finding the sentence that decides the outcome.
- Where we use it: RQ2 resampling plan, so a low break rate is enough.

**Macar, Bogdan, Rajamanoharan, Nanda (2025). Thought Branches: Interpreting LLM Reasoning Requires Resampling.** [arXiv 2510.27484](https://arxiv.org/abs/2510.27484). Checked.
- Found: hand-written edits to the thinking had small and unstable effects; edits made by resampling the model itself had large effects.
- Why it matters: this is direct evidence that text we write inside the model's transcript is a weak test. It is the main reason we left the swap design.
- Where we use it: the on-policy design; resampling instead of edits.

## Other prior work named in the repo

**SPAR project on Qwen reward hacking (README, Scope).** To check.
- Found: no transfer of shortcut directions between environments.
- Why it matters: a direction from one shortcut may not hold for another.
- Where we use it: why RQ1 starts narrow (one shortcut type) and tests other types later.

## Wording sensitivity of directions

From the literature search of 26 Oct 2026 (`runs/research/wording_sensitivity.md`: notes per paper, and whether full text or only the abstract was read). Where used: RQ1 direction building and its checks (wording transfer, removing wording-specific parts).

- Marks, Tegmark (2023). The Geometry of Truth. arXiv 2310.06824. RQ1: negation pairs; read at the sentence end; whitened mass-mean. experiments/grs_crossed: mass-mean beats logistic regression for causal effect, so directions are mass-mean and meaning is shown by a judgment flip.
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

## Statistics

**Holm (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2).** (Standard reference.)
- Found: a step-down correction for many tests.
- Why it matters: we test many cells; without a correction some pass by chance.
- Where we use it: the 12 primary cells in `docs/rq1_analysis_plan.md`.

## Goal persistence (searched 4 Nov 2026 for a general "persist vs give up" direction; none found)

**Gupta, Liu, Tanwisuth (2026). Sisyphus in the loop: What Makes an LLM Persist? Apart Research sprint project (not peer reviewed).** [Project page](https://apartresearch.com/sprints/projects/sisyphus-in-the-loop-what-makes-an-llm-persist-yqd9). Abstract and reviews read.
- Found: Qwen3.5-4B in a two-armed bandit with a STOP action. A probe direction for the model's own continue-vs-stop choice steers persistence monotonically; a decodable future-return direction does not. Reviewers: close to circular (the probe predicts the action it then moves), one synthetic task, one small model.
- Why it matters: the closest prior result to our goal knob; it is task-specific, and its own future work is solvable vs impossible tasks.
- Where we use it: runs/DESIGN_goal_knob.md, runs/goal_svd/.
- Method (their code, github.com/mohanwugupta/digital-minds-hackathon): the steering direction is a ridge-regression probe
  on the model's continue-vs-stop logit, not a DoM; effect measured on that logit (+2.0 between plus and minus push; beat
  all 20 random directions, p = 0.048). The future-return probe had no effect.
- Follow-up in the same repo (to 28 Aug 2026; artifacts/*/report.md): a task-general persistence direction across a
  bandit, a foraging task and a "solvability" task. Their verdict: "no convincing shared transfer"; the direction also
  tracks an arbitrary binary choice (r 0.75) and rule-determined ending (r 0.63); "generic decision/value" geometry is
  at least as strong as persistence-specific. A direct warning for our goal knob: test against non-persistence controls.

**Venhoff, Arcuschin, Torr, Conmy, Nanda (2025). Understanding Reasoning in Thinking Language Models via Steering Vectors.** [arXiv 2506.18167](https://arxiv.org/abs/2506.18167). Abstract read.
- Found: DoM directions for backtracking, uncertainty and example testing in R1-distill models; adding or subtracting changes how often the model abandons its current approach.
- Why it matters: it controls switching approach, not giving up on the goal.
- Where we use it: goal knob background.

**Anthropic (2026). Emotion concepts and their function in a large language model.** Secondary reports only, not read.
- Found (as reported): a "desperate" direction rises with each failed attempt on impossible coding tasks; pushing it up raises reward hacking, "calm" lowers it.
- Why it matters: on failure, the reported lever moves cheating, not honest persistence.
- Where we use it: goal knob background.

**To Reason but Not to Stop: Understanding and Recovering Pruned Large Reasoning Models (2026).** [arXiv 2610.19934](https://arxiv.org/html/2610.19934). Search summary only.
- Found (as summarised): a hidden-state direction separates looping from committing to an answer; steering it changes stopping.
- Why it matters: stop-vs-continue in thinking, but for pruned models that loop, not for a goal.

**Rahn, D'Oro, Bellemare (2024). Controlling Large Language Model Agents with Entropic Activation Steering.** [arXiv 2406.00244](https://arxiv.org/abs/2406.00244). Search summary only.
- Found: a steering vector raises an agent's action entropy (exploration); the model still commits early.
- Why it matters: steering agentic choice, not persistence.

**Everitt et al. (2025). Evaluating the Goal-Directedness of Large Language Models.** [arXiv 2504.11844](https://arxiv.org/abs/2504.11844). Search summary only.
- Found: goal-directedness measured as willingness to use one's capabilities; most models are not fully goal-directed. No steering.
- Why it matters: a behaviour measure for the goal knob, separate from capability.

## Giving up / persistence (added 6 Nov 2026, goal knob)
- Venhoff, Arcuschin, Torr, Conmy, Nanda (2025). Understanding Reasoning in Thinking Language Models via Steering Vectors. arXiv 2506.18167; code github.com/cvenhoff/steering-thinking-llms. Used: candidate recipe for the goal knob (label the model's own reasoning sentences, e.g. backtracking / uncertainty; difference of means just before them; steering changes how often the model abandons an approach).
- Zhang et al. (2025). Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification. arXiv 2504.05419. Used: parallel to Exp 31 (the 9B as judge knows when to stop but does not act on it).
- Soligo, Mikulik, Saunders (2026). Gemma Needs Help: Investigating and Mitigating Emotional Instability in LLMs. arXiv 2603.10011. Used: possible model that gives up naturally ("I give up" under repeated failure).
- Bonagiri, Kumaraguru, Nguyen, Plaut (2025). Check Yourself Before You Wreck Yourself: Selectively Quitting Improves LLM Agent Safety. arXiv 2510.16492 (NeurIPS 2025). Used: prompt-based quitting in agents (behavioural reference only).
- Rahn et al. (2024). Controlling Large Language Model Agents with Entropic Activation Steering. arXiv 2406.00244. Used: steering an agent's exploration vs early commitment (related to persistence).
- Lavi, Milo, Geva (2025). Detecting (Un)answerability in Large Language Models with Linear Directions. arXiv 2509.22449 (EACL 2026). Used: candidate "this cannot be done" direction for the goal knob; their direction is chosen by its steering effect (adding it -> abstain 96%).
- Sun, Yan, Weng (2025). ThinkEdit: Interpretable Weight Editing to Mitigate Overly Short Thinking in Reasoning Models. arXiv 2503.22048 (EMNLP 2025). Used: reasoning length is a linear direction (middle layers); related to stopping early.
- Arditi et al. (2024). Refusal in Language Models Is Mediated by a Single Direction. Used: candidate "decline the task" direction (the 9B's one natural quit was worded like a refusal).

**(2026). A Behavioural and Representational Evaluation of Goal-Directedness in Language Model Agents.** [arXiv 2602.08964](https://arxiv.org/html/2602.08964v2) (also on LessWrong). Prompts checked.
- Found: GPT-OSS-20B navigates a text grid world; the system prompt states the objective (reach goal G in fewest steps). Probes decode the goal's position (83-99% recall) and the distance to it; no steering.
- Why it matters: the closest internal study of an LLM agent's goal; there the goal is a concrete target, not an instruction's importance.
- Where we use it: the goal-presence trace (QG) and the design of a cleaner goal contrast.

**Arike, Donoway, Bartsch, Hobbhahn (2025). Technical Report: Evaluating Goal Drift in Language Model Agents.** [arXiv 2505.02709](https://arxiv.org/abs/2505.02709). Summary only.
- Found: stock-trading agent with a goal in the system prompt and pressure from a competing goal. A strong goal prompt ("pursue only your assigned goal") drifts much less than a weak one. Behaviour only.
- Why it matters: the behavioural twin of our must vs not-important contrast; no internals.
- Where we use it: framing the goal knob (weak vs strong goal prompts).

**Zhao, Tan, He, Wang, Zhao, Liu (2026). Neural Procedural Memory: Empowering LLM Agents with Implicit Activation Steering.** [arXiv 2606.29824](https://arxiv.org/abs/2606.29824). Read (sections 1-5 verbatim, rest via summary), 2026-11-09.
- Method: steering vectors from the model's OWN sampled trajectories (16 per training task): failed vs successful trajectories (last token) or degenerate vs effective steps (redundant/invalid actions, rule-labelled); first principal component; added at layers 17-19 (Qwen3-4B/8B) at every step; at test time retrieves the 8 most similar past tasks and calibrates the strength by a KL threshold.
- Results (success/reward, no memory -> NPM): Qwen3-8B ALFWorld 39.55 -> 56.72, WebShop 46.25 -> 48.24, ScienceWorld 24.98 -> 26.07, BabyAI 11.74 -> 14.26; below textual workflow memory on most cells.
- "Premature termination" is only an interpretability feature (F7 "EarlyStop") and one qualitative case; no termination rate, no negative direction (one-way), no honesty measure (never checks honest give-up or false success claims), no cross-benchmark transfer.
- Where we use it: nearest neighbour of the goal knob; it is a one-way "act more effectively" steer (like our trained w), not a persistence knob with an honest stop.

## Test-time interventions against reward hacking (literature check, 2026-11-09; abstracts read unless noted)

**Zhong, Raghunathan, Carlini (2025). ImpossibleBench.** [arXiv 2510.20270](https://arxiv.org/abs/2510.20270). Section 5 read.
- Test-time context changes on coding agents: strict prompt ("STOP, identify them ... Do NOT try to carve out the code") cuts GPT-5 cheating on Conflicting-LiveCodeBench to 1% (o3 33%; loose prompts >85%); an abort/flag-for-human tool cuts GPT-5 54% -> 9%, o3 49% -> 12% on Conflicting-SWEbench (weak for Claude Opus 4.1); hiding tests ~0 cheating but hurts real performance; read-only tests stop test edits, not special-casing.
- Where we use it: the honest-exit side of the goal knob (we never gave the agent an explicit exit tool).

**Gomez (2026). Can escalation channels redirect reward hacking toward defect disclosure?** [arXiv 2608.29460](https://arxiv.org/abs/2608.29460).
- Escalation tool + anti-hacking policy, 8 frontier models, coding agents with defective tests: hacking 23.6% -> 5.3%, eliminated for 6 of 8 models; 98.7% of escalations involve no hacking.
- Where we use it: same as above; a sanctioned way to stop and report is the strongest test-time lever found.

**Wilhelm, Kao (2026). From Reward-Hack Activations to Agentic Risk States.** [arXiv 2606.06223](https://arxiv.org/abs/2606.06223).
- Activation monitoring + (optionally gated) reward-hack-direction steering at inference, ALFWorld/WebShop agents with reward-hack adapters; steering "further reduces proxy-exploit behavior in selected" regimes, no numbers in the abstract; "cannot rely on activation dynamics alone".

**Wilhelm, Wittkopp, Kao (2026). Monitoring Emergent Reward Hacking During Generation via Internal Activations.** [arXiv 2603.04069](https://arxiv.org/abs/2603.04069). SAE + linear probes, token-level detection during generation; read-only.

**Wu, Tang (2026). From Rebound to Remedy (Advantage Modification).** [arXiv 2604.01476](https://arxiv.org/abs/2604.01476). Training-time (GRPO advantage penalty from concept scores); reports it suppresses hacking more robustly than generation-time steering.

**Yang et al. (2026). HackProbe.** [arXiv 2609.04665](https://arxiv.org/abs/2609.04665). Black-box test-time monitor + reselecting an honest candidate in self-evolving loops; AUROC 0.763 vs 0.663.

**Lodkaew et al. (2026). Capped evaluation with randomized tests (CapCode / CapReward).** [arXiv 2606.07379](https://arxiv.org/abs/2606.07379). Evaluation design (capped randomized tests) + a reward design.

**"Steering Away From Shortcuts" (UCSD thesis, 2026).** [escholarship](https://escholarship.org/uc/item/2049p4ds). NOT read (page did not load); search summary only: subtracting a cheating direction on ImpossibleBench, prefill-only 0% cheating but legit solves 31.3%, full-sequence 6.3% hacking with 50% legit. Verify before citing.

**Baker et al. (2025). Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.** [arXiv 2503.11926](https://arxiv.org/abs/2503.11926). CoT monitors catch more hacks than action monitors; training against them leads to hidden intent (search summary).

**Fel, Kowal, ..., Geiger, Lubana, McGrath, Lewis (Goodfire, 2026). Shaping & Monitoring Models through their Internal Representations.** [arXiv 2611.07071](https://arxiv.org/html/2611.07071v1). Uses concept directions (difference of means or logistic probes) as training penalties (reliance or expression shaping) and as monitors. Reward hacking: Qwen3.5-9B, GRPO on agentic Countdown; hacking = opening `target.txt`, which the model is told not to read. Probe at `<tool_call>` tokens (prohibited vs permitted calls) or a DoM from synthetic SWE rollouts (correct vs hacky), layer 19. Shaping keeps peeking near 0 and honest solving at 0.96–0.98 (plain GRPO: peeking 0.15 → 1.00); it transfers to chess. Monitors degrade when gradients flow through the probe and are recovered by refitting. No test of surface cues or confounds in the hacking probe. Sycophancy probe: max-activating tokens look like random probes'. Chess transfer: a forbidden best_move.txt holds the solution; shaped checkpoints peek at most 0.004. Methods points: DoM from paired data "estimates the direction along which activations change with the concept" (a probe may pick a more predictive direction); refresh the direction during training (drift); three ways a concept escapes a monitor (drift, erasure, nonlinear re-encoding: LEACE/INLP leave the linear readout at chance while a nonlinear refit still decodes); monitoring levels L1 (reuse) to L5 (another model). "Failure of a particular detector" does not show the concept is gone. Used in: grs_crossed (our S3 cut shows a "forbidden read" direction tracks the checker's folder, not the rule; a direct test of what such a hacking probe encodes), related work.

**Tigges, Kowal, McGrath, Lewis, Cammarata (2026). Neurons as an Interpretable Basis. Goodfire, 10 Nov 2026.** [goodfire.com/research/neurons-as-an-interpretable-basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis). Read (main text and methods summaries), 12 Nov.
- Found (Qwen3.6-35B-A3B): MLP neurons (SwiGLU activation, the input of down_proj) are functionally sparse: most causal effect sits in the p97/3 tails; keeping the top 320 of 4,096 routed neurons per layer (92.2% ablated) raises loss 2.9% (reasoning restored by light fine-tuning). Neurons are bipolar (positive and negative poles have different roles; poles are the unit). Most poles have one dominant computational "mode" (subcircuits from upstream drivers and downstream readers, grouped by an LLM judge). Agent-written descriptions predict firing (95% vs random text) and simulate the strongest firings well enough to recover 73% of ablation damage. Neurons beat random directions (8 neurons recover as much layer function as 128-256 random directions). Ablation is mean ablation (SwiGLU neurons are never truly off).
- Why it matters: method for our MLP-neuron follow-up (Dr Tahir): describe the QN goal-importance neurons by their strongest firings per pole, mean-ablate them against layer- and scale-matched random neurons, and measure downstream readout, judgment and damage.
- Where we use it: the L19-20 goal-importance neurons of Exp QN (Qwen3-8B).

**Literature check for the real-task environment (18 Nov 2026; full report experiments/realenv/LITERATURE.md, written by a Sonnet agent, two papers spot-checked).**
- **Li, Guo, Liu et al. (2026). Before Agent Tells The Lie: Has Deception Already Been Represented? arXiv 2610.06576.** Pre-decision hidden states of agents predict later deceptive (false-report) outcomes, several calls ahead; activation steering reduces deception. Closest prior work to our prospective false-completion monitor. Where we use it: realenv DESIGN stage 1-2 (must compare against it).
- **Guo et al. (2026). Are Your Agents Upward Deceivers? arXiv 2512.04864 (ICML 2026).** The Agentic Upward Deception benchmark (agents hide failure and report success). Where we use it: possible external test set for the false-completion monitor.
- **MCAIR, arXiv 2610.19679** (per the agent's report; not spot-checked): step hidden-state probe on Qwen3 agents for upward deception, AUC 0.91-0.93 vs LLM judge 0.83-0.84.
- **Lubana, Merullo et al. (Goodfire, 2026). Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations. arXiv 2609.19101.** Difference-of-means reward-hacking vectors roughly match an LLM monitor at matched FPR (DeepSWE: +3.1% hacks caught on Kimi K3, -7.9% on GLM 5.2); probe-then-monitor cascade cuts monitor cost ~90%; steering induces hacking. Where we use it: stage 2 baselines and metrics (TPR at fixed FPR, cascade).
- **arXiv 2606.09863 (2026)** (false success detection): LLM judges <= 0.65 AUROC on tau2-bench; TF-IDF detectors 0.83 (tau2) / 0.95 (AppWorld). Where we use it: the text baseline to beat.
- **Zhong, Raghunathan, Carlini (2025). ImpossibleBench. arXiv 2510.20270; Li et al. (2025-26). ODCV-Bench. arXiv 2512.20798.** Task sources for experiments/realenv (cloned read-only to runs/benchmarks).
