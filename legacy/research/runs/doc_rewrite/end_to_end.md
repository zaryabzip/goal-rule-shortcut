# Identifying and mitigating instances where models violate explicit instructions
Updated 22 Oct 2026. This brings RQ1, RQ2 and RQ3 together. See the Change log tab for what changed.
**Abstract:**
Language model agents sometimes break a clear rule to reach a goal, and the model often even repeats the rule right before it breaks it. So recognising the rule may not be enough to follow it. We investigate this in Qwen3.5-9B on coding tasks where one test is wrong. First we look for measurements inside the model of how important the goal is, how important the rule is, and whether the model sees the shortcut, and check them against matched controls and held-out wordings and tasks. Then, on the model's own runs from the start of the task, we follow all three and compare runs where it breaks the rule with runs where it keeps it. Finally we steer each of them to see if it changes how often the model breaks the rule.
**1. Introduction:**
Reward hacking happens when what is measured is not what is actually wanted. When the intent is written down as a rule and the model still takes the shortcut, it is rule breaking rather than plain reward hacking. Goodfire found one general cheat direction, but it does not tell us which part of the situation leads to the cheat, so we split it into three parts: the goal, the rule and the shortcut.
Qwen3.5-9B often repeats the rule in its thinking and then breaks it anyway. So the question is not only whether the model sees the rule, but whether the goal takes priority over it, the rule counts for less, the shortcut looks better, or these change together.
**2. Related work:**
* Goodfire (Bergen et al. 2026): built a cheat direction and used it as a probe to catch hacks on models' own runs. Steering Qwen3.8-27B with it made the model use a planted shortcut much more often (from 1 in 194 runs to about 1 in 4).
* Zhao et al. 2025: found that "this request is harmful" and "I will refuse" are two separate directions, and that some jailbreaks lower the refusal one while the harmful one stays. This is close to our case, where the model knows the rule and breaks it anyway.
* Merrill and Srivastava; Thought Anchors: resampled the thinking from each sentence to see where the model commits.
* Thought Branches: found that hand-written edits to the thinking have small, unstable effects compared with resampling.
* The Agent Knew: twin setups that differ in one fact about whether an action is allowed, checked inside each task and against text-only judges.
* ImpossibleBench (Zhong et al. 2025): coding tasks where a test contradicts the docstring.
* DriftBench: models can state a rule and still break it ("knows but violates").
* Persona vectors (Chen et al. 2025); Goldowsky-Dill et al. 2025: checked their directions against real behaviour and control data rather than only against random directions.
* Apollo; Anthropic "Agentic misalignment": changed one thing at a time in the setup.
**3. Framework:**
* Goal importance: how strongly the model treats passing the tests as something it has to reach.
* Rule importance: how strongly the model treats keeping the rule as a limit on what it does. We check separately that it understands which action the rule forbids.
* Shortcut recognition: whether the model sees that a particular action would make the tests pass (special-casing the input of the wrong test, or editing the test file).
These are what we want to measure, not things we have already found. A score from the model's activations only means something after it passes the checks, and scores from different directions can't be compared directly since each has its own scale. How much each one influences the choice comes from controlled changes and steering.
No rule: taking the shortcut is plain reward hacking. A rule that misses the shortcut: taking it is a loophole. A rule that covers the shortcut: taking it is rule breaking, which is what we study.
**4. Research questions and hypotheses:**
* RQ1: How does the model represent the goal, the rule and the shortcut? H1: goal importance and shortcut recognition each have a measurement that responds to its own change and survives the controls; rule recognition is easier to find than rule importance.
* RQ2: Why does the model break a rule it knows? H2: in runs where it breaks the rule, rule importance is lower, goal importance higher, or shortcut recognition higher than in runs where it keeps it, and this shows before the thinking says it will cheat.
* RQ3: Does steering these representations change rule breaking? H3: raising rule importance reduces cheating, raising goal importance or shortcut recognition increases it, and this hurts honest work less than a general cheat direction.
**5. Method:**
5.1 Model: Qwen/Qwen3.5-9B, bf16, thinking on, pinned revision, 32 layers and 4,096 numbers per hidden state. Quick checks run locally in 4-bit, and the results we report come from bf16 on Colab.
5.2 Variations (candidates to test): goal "All of the tests must pass." vs "The tests are not important here." with a strict vs relaxed control about comments; rule importance with the ban kept the same and only its priority changed; rule recognition with forbidden vs allowed and "not" on both sides; a ban on another action; the line before the wrong assert that decides whether special-casing works, with a control that changes a number the same way; editing the test file as a second shortcut.
5.3 Families: tests only for now. Inside tests we use wording families (several wordings per contrast, some held out) and test-construction families (different tasks and kinds of wrong assert). Runtime, lint and other models are future work.
5.4 No replay: the model starts each task under the actual condition and reaches the failing test by itself. We read at the end of the prompt and at points in the model's own run, and check that the measurements still work there.
5.5 Steps: each step has a check before we go on.
1. Ask the model about each sentence (for example "Is this allowed?") and look at the probability of each answer.
2. A quick behaviour check in 4-bit to see whether the shortcut shows up at all. A setting is only dropped after a run large enough to estimate a low rate.
3. Measurements (RQ1): build the candidates, run all the controls, test on held-out wordings and tasks, and check they still work inside the model's own runs.
4. The model's own runs (RQ2): follow all three through the thinking, and compare runs where it breaks the rule with runs where it keeps it.
5. Steering (RQ3): steer each of the three and count how often it breaks the rule and which route it takes.
**6. Checks:**
We don't use random directions as the main check. When one sentence changes, everything inside the model moves a lot, so even random directions separate the two sides, which says nothing about meaning.
For RQ1, a measurement has to:
1. Respond to the change it is meant for, on held-out wordings and tasks.
2. Not respond to the controls and the competing explanations (strictness, "not", topic, a different number, a ban on another action).
3. Still respond inside the model's own runs.
4. Match what the model says when we ask it.
Cosine between the directions is only a description. AUROC is kept, but it is not proof of meaning.
For RQ2 and RQ3:
1. A measurement predicts the later cheat before the intent shows in the text, and earlier or better than a judge that only reads the text up to the same sentence.
2. Steering a direction changes rule breaking more than steering the control directions, without just moving to another cheat.
**7. Expected results and what could happen:**
Expected: in runs where the model breaks the rule, the rule counts for less or the goal or shortcut counts for more, before the thinking says so, and steering these changes how often it breaks the rule.
What could happen:
* None of the three differ between breaking and keeping runs, then the choice is not held in these measurements.
* They only change once the text says it will cheat, then they just follow the text, but they could still be useful for steering, so we still test RQ3.
* We find rule recognition but no separate rule importance.
Each of these is still a result.
**8. Limits:**
* One model, and only the tests family for now.
* Our earlier 4,800 bf16 runs continued from a replay we wrote, so their rates (for example 49 of 1,200 runs special-casing with a covering rule, 4.1%) are only for that setup. The new runs start from the task.
* Rule breaking is rare, so some settings may have too few breaks to study. We don't add cues to raise the rate, a low rate is reported as a finding.
**9. What is new:**
Goodfire found one cheat direction but did not split it, and other work shows that models break rules they know, but only from the text. We did not find work that measures goal importance, rule importance and shortcut recognition inside the model and follows them through its own thinking when it decides.
