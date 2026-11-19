Advice request (read-only; no code). Repo: current directory. Think hard; be concrete and honest about odds.

Follow-up to experiments/realenv/review/codex_carrier_msg.md and your reply codex_carrier_reply.md (rank-16 OV subspace in the
request-reading heads, about one-in-three odds).

The user has widened the target. Their words: "fixed goal vector is not what i meant, just something... anything... that is
task general... that the model uses for sure..."

So the target is NOT necessarily a vector that holds the goal content. It is ANY task-general internal thing in Qwen3-8B that
(a) is the same mechanism/feature across tasks and domains (built on some domains, holds on held-out ones), and (b) the model
provably USES for goal-directed agent behaviour: removing it hurts goal-directed actions beyond matched controls, and
restoring or adding it helps or changes behaviour in the predicted way, on real agent tasks (experiments/realenv/v6).

Already in hand (read experiments/standing_signal/NOTES.md from "Goal v4" to the end, TESTS3_DESIGN.md, and runs/realenv_v6b/
analysis if useful):
- Request-reading heads: the same top 512 heads across domains carry 86-92% of the request's effect; random heads ~0; 46/46
  tasks. They also read other useful sentences (not goal-only). This is a task-general mechanism that is used, but it is
  routing, already found.
- Goal-status (met / not met) direction: reads held-out real tasks (work-remaining part transfers strongly to held-out
  domains; wrong-result part does not); steering at +4 SD on toy tasks gave 19/20 false "done" claims. Real-task steering at
  2 SD was inconclusive; a 4 SD rerun with random and column-matched controls is running now. A neuron-level clamp test of
  it is running on Kaggle.
- Goal-presence direction transfers but removing it does not hurt.

Question: which single task-general thing is MOST LIKELY to pass both bars (same across held-out domains AND causally used,
beyond controls, on real agent tasks), given this evidence? Weigh at least: the goal-status direction as is (is it enough if
v6c steering passes?); a "work remaining / next step" signal; the query side of the request-reading heads; a shared OV
output subspace (your last idea); anything better. For the best one give: why it is likely to pass, exact contrast and read
point, the causal test with controls and a null that must fail, the pass bar, a cheap first step (forward passes, Kaggle 2x T4
or Colab), the drop condition, and your honest odds. Respect the constraints in codex_carrier_msg.md. Concise.
