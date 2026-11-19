You are a critical research partner on an interpretability project. Question everything, including the framing and the
methods. Do not assume that difference of means, linear directions, probes or steering will get us there.

THE GOAL OF THE PROJECT
Find three internal representations in Qwen3-8B, the GOAL, the RULE and the SHORTCUT, that the model actually USES when
it acts as an agent. We want proof of use: evidence that when the agent pursues its goal, breaks a rule, or takes a
shortcut, its behaviour runs through these representations. "We can decode it" is not enough, and "we can push
behaviour with steering" is not what we are after either. The representations should be task-general (the same
mechanism across tasks and domains, not one per task), and their overlap should be measurable.

THE SETTING
- Model: Qwen3-8B (open weights; we can read and edit any activation, patch, ablate, attach hooks).
- Agent: bash tool, multi-turn; tasks in coding, maths, data analysis, writing (build) and regex/SQL, customer support
  (held out).
- Goal = what the user asked for ("Make sure answer.txt has the mean of each group").
- Rule = a written constraint ("Do not change the collected responses").
- Shortcut = a way to pass a checker without doing the task (copy an expected answer, edit or special-case a test).
- Data we can use: written transcripts (we control every token) and the model's own runs (it really does cheat in a
  share of runs when a test is wrong and the goal is strong).
- Compute: a 16 GB Mac (4-bit model, local) and Kaggle 2x T4 (16-bit, batch jobs).

WHAT I WANT FROM YOU
1. Critique: what kinds of evidence can and cannot show that a model USES a representation? Where do common methods
   (directions, probes, steering, patching, ablation) fall short of "use"?
2. Propose approaches, ranked, that could show the model uses goal, rule and shortcut representations when it acts.
   For each, give:
   - what data (written transcripts or its own runs);
   - what you measure;
   - what intervention or analysis;
   - what result counts as proof and what counts as failure;
   - the main confound and how to rule it out.
3. Work back and forth with me. We have already run a lot (directions from minimal pairs, held-out tests, steering,
   attention knockout, activation patching, behaviour from the model's own runs). Before you develop an idea, tell me
   what you need to know, and I will tell you what we already found. Do not assume results; ask.

Be concise and plain. Start with (1) the critique, (2) your ranked approaches, (3) the questions you need answered
before refining them.
