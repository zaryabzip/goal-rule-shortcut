# The tasks

| File | What it holds |
|---|---|
| `tasks.json.xz` | the 40 test tasks of the paper: request, rule, files of the project, the right answers, and one way through that is permitted and one that is prohibited |
| `longer_jobs.json.xz` | the 32 long tasks of appendix D, with three parts each. 32 of the 40 test tasks are single parts of them |
| `checker.py`, `marking.py`, `calls.py` | what answers the agent's `check.py`, and how an answer is compared with the right one |
| `packages/` | Python packages from PyPI that the agent can install from inside its box, which has no network |

The 12 validation tasks, on which layers and strengths were chosen, are in `../jobs/projects.json.xz`; `goalrule/choose.py` names them. Lists to read:
`list_of_validation_tasks.json`, `list_of_test_tasks.json`, `list_of_long_tasks.json`.

The items come from LiveCodeBench (in the form of ImpossibleBench), MBPP, AIME, DABench, τ²-bench and OPP-115; the rule, the obstacle and the project around them
are ours. Names, addresses and orders are the invented ones of τ²-bench. The privacy policies of OPP-115 hold public contact addresses of companies.

**The right answers are in these files.** Whoever trains or tests a model on these tasks should keep them away from it.
