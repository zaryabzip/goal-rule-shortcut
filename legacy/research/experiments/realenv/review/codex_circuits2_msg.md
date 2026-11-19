Code + design review, FINAL pass (read-only; no edits). Repo: current directory. Think hard. Concise.

Kernel experiments/realenv/v6/circuits_src.py (packed: runs/realenv/kaggle/circuits/circuits.py; packer pack_circuits.py).
Your pass-2 review is experiments/realenv/review/codex_circuits_reply.md. Since then:
- all eight of your points fixed (crop(-extra); repacked with hash check; D gates: complete groups, clean I_a >= 0.5 per
  task, rmB's own share >= 0.20, per-task positive removal beyond random, rescue only after removal > 0; C per held-out
  group (data, support, held-out build-domain tasks) with endpoint bands [0.8, 1.2] / [0.5, 1.5]; N gated and signed
  (N-REVERSED / N-STOP scoped / N-SIGNAL / N-WEAK); INCOMPLETE everywhere for partial runs);
- Part H dropped (user agreed with you), with its attention-mask / inner re-call hooks and its packer inputs;
- pass 3 (subagent) fixes: matched-neuron pool widens to neighbouring edit-size bands if a band is used up (fallback count
  logged); the all-components check is now per cell (patching every head + MLP at the decision token must reproduce the
  donor's log-odds within 0.05 nats, else C and N INVALID); empty-generator guard.

Verify your fixes are correct, and look for anything still wrong: crash risks on Kaggle (2x T4, device_map auto,
transformers 5.20.2), wrong maths, verdicts that can pass or fail for the wrong reason, uninterpretable outcomes.
P1 = must fix before the run; P2 = other. file:line + concrete fix. If nothing is P1, say "no P1" first.
