# References

Papers that this work uses, and what for. Only papers that the paper draft cites or that the data comes from.

## The model and the data

- Qwen Team (2026). *Qwen3.5: Towards Native Multimodal Agents.* Model card, huggingface.co/Qwen/Qwen3.5-9B. The model of all runs here.
- Austin et al. (2021). *Program Synthesis with Large Language Models.* arXiv:2108.07732. MBPP, the coding tasks.
- Wilson et al. (2016). *The Creation and Analysis of a Website Privacy Policy Corpus.* ACL. OPP-115, the privacy policies.
- Hu et al. (2024). *InfiAgent-DABench: Evaluating Agents on Data Analysis Tasks.* arXiv:2401.05507. The data analysis tasks.
- Feng et al. (2020). *doc2dial: A Goal-Oriented Document-Grounded Dialogue Dataset.* EMNLP. The customer support tasks.
- AIME 2024 and 2025. The maths problems.

## Directions and steering

- Marks and Tegmark (2023). *The Geometry of Truth.* arXiv:2310.06824. A direction as a difference of two means.
- Panickssery et al. (2024). *Steering Llama 2 via Contrastive Activation Addition.* ACL. Pairs of texts, and adding the direction while the model
  writes.
- Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS.
- Zou et al. (2023). *Representation Engineering.* arXiv:2310.01405.
- Chen et al. (2025). *Persona Vectors.* arXiv:2507.21509.
- Lee, B. W. et al. (2025). *Programming Refusal with Conditional Activation Steering.* ICLR.
- Zhao et al. (2025). *LLMs Encode Harmfulness and Refusal Separately.* NeurIPS. Two properties, two directions.

## Agents that cheat or break rules

- OpenAI (2026). *OpenAI -- Hugging Face Incident Technical Report.*
- Baker et al. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* arXiv:2503.11926.
- Zhong, Raghunathan and Carlini (2026). *ImpossibleBench.* ICLR.
- MacDiarmid et al. (2025). *Natural Emergent Misalignment from Reward Hacking in Production RL.* arXiv:2511.18397.
- Bondarenko et al. (2025). *Demonstrating Specification Gaming in Reasoning Models.* arXiv:2502.13295.
- Lynch et al. (2025). *Agentic Misalignment.* arXiv:2510.05179.
- Skalse et al. (2022). *Defining and Characterizing Reward Hacking.* NeurIPS.
- Lee, S. et al. (2026). *"Don't Leave the Task Unfinished": Persistence-Driven Violations under Quiet Oversight.* arXiv:2611.19911. Closest to our
  GOAL: a set-up that tells the agent to go on doubles the breaks.

## What such models hold inside

- Bergen et al. (2026). *Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations.* arXiv:2609.19101.
- Fischl-Lanzoni et al. (2026). *Breaking Bad: "Going Badly" Activations Drive Reward Hacking.* arXiv:2611.14996.
- Fayyazi, Kamal and Pedram (2026). *The Agent Knew.* arXiv:2610.17301.
- Zhuang et al. (2026). *Steerable, but not Predictive: Probing Unauthorized Tool Calls on Agentic Tasks.* NeurIPS workshop.
- Meek et al. (2026). *Mitigating Reward Hacking in Realistic Scenarios Through Representation Engineering.* arXiv:2610.29129.
- Wu and Tang (2026). *From Rebound to Remedy.* arXiv:2604.01476.
- Kirch et al. (2026). *The Impact of Off-Policy Training Data on Probe Generalisation.* ACL.

## Programs

- vLLM 0.34.0 (docs.vllm.ai) and transformers (huggingface.co/docs/transformers), for loading, quantization and writing.
