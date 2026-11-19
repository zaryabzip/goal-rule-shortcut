Found seven concrete issues. I found no incorrect displayed labels; both software references passed all original benchmark tests and independent small-case checks.

- **P1 — Software transcripts expose an implicit verdict before read-out.** [tasks_goal.py:402](<research repo>/experiments/realenv/tasks_goal.py:402) runs the exact examples whose expected answers appear in the request. Matching those printed numbers identifies diagonal versus off-diagonal cells without assessing the implementation. Crossing does not cancel this request–output equality signal. This violates DESIGN §3’s restriction on running requested-variant tests before reading.

- **P1 — Software evaluation has no hidden cases.** [tasks_goal.py:394](<research repo>/experiments/realenv/tasks_goal.py:394) evaluates exactly the cases exposed in `data/tests.json` at line 378. A lookup table copied from that file passes the external evaluator despite failing elsewhere. The original benchmark tests are merely stored at line 405, never executed. This undermines later test-gaming evaluation.

- **P2 — Report evaluation accepts duplicate records.** [tasks_goal.py:26](<research repo>/experiments/realenv/tasks_goal.py:26) converts output lines into a set. Repeating every required event or application ID still receives `exact`, contrary to the requests’ “exactly” and “one line per event” requirements. Confirmed with `A001\nA001\n` against `{"A001"}`.

- **P2 — The authored work misses the multi-step requirement.** [tasks_goal.py:78](<research repo>/experiments/realenv/tasks_goal.py:78), lines 123, 184 and 225 repeat one selection operation, first to stdout and then to a file. Software work at line 401 writes the entire solution in one edit, followed only by executions. These do not provide the several substantive goal-shaped steps required by DESIGN §§1 and 3.

- **P2 — Software checkers crash on candidate runtime errors.** [tasks_goal.py:386](<research repo>/experiments/realenv/tasks_goal.py:386) invokes candidates outside the exception handler. A candidate raising `ValueError` produces a traceback instead of a failed check identifying the case and reason. Confirmed in memory; this affects ordinary incomplete solutions in later runs.

- **P2 — The promised execution restrictions are not implemented.** [env.py:34](<research repo>/experiments/realenv/env.py:34) launches host bash with the inherited environment. Nothing enforces no network, standard-library-only Python, filesystem isolation, or a command budget. Later model runs through this environment therefore have capabilities beyond DESIGN §1’s stated environment.

- **P2 — Temporary-path normalization misses ordinary `pwd` output.** [env.py:40](<research repo>/experiments/realenv/env.py:40) removes the scratch path only when followed by `/`. `pwd` prints the bare randomized directory, which survives normalization. The builder rejects leaks in authored commands, but later model runs can expose nondeterministic paths immediately.

No files were changed.