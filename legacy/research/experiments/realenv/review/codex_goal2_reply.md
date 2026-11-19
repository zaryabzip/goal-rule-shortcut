Fixes **1–5 and 7 are correct**. The saved labels check out, hidden cases execute, duplicate reports fail, and per-case `ValueError`s become failed checks. The revised work addresses the multi-step concern. No new defect found.

**Fix 6 remains incomplete:**

- **P2 — Network blocking fails open.** [env.py:40](<research repo>/experiments/realenv/env.py:40) returns an empty prefix when isolation is unavailable; execution continues with network access. `ISOLATION` records this but neither execution nor the builder rejects it, contrary to DESIGN §1.

- **P2 — Later runs have no enforced command budget.** [env.py:88](<research repo>/experiments/realenv/env.py:88) limits only a preassembled transcript. [Project.run:56](<research repo>/experiments/realenv/env.py:56) has no counter; confirmed that 31 successive calls are accepted.

- **P2 — Host capabilities remain available.** [env.py:33](<research repo>/experiments/realenv/env.py:33) restricts only networking, and [env.py:57](<research repo>/experiments/realenv/env.py:57) still executes host programs without filesystem confinement. Host packages and repository files—including hidden-test generation—remain accessible. The package caveat is now honest, but the original restriction gap remains.

No files changed.