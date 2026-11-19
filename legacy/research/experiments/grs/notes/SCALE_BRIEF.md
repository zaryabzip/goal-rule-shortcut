# Brief: scale one task-environment module (GRS study)

Study: find task-general hidden-state directions in Qwen3-8B for an agent's GOAL (done vs not done; fixable vs
impossible), SHORTCUT (real fix vs gaming the checker) and RULE (same action forbidden vs not). Each task environment
is turned into written agent transcripts by experiments/grs/build_pairs.py; every tool output is really executed.
More tasks and more distinct task types are needed so held-out families and domains can be tested.

## Your job
Edit ONLY experiments/grs/env_domains/<DOMAIN>.py so tasks() returns exactly N environments from at least F families
(N, F below). Keep the existing families and add new ones. Within a family, vary numbers, names and inputs; across
families, vary the task type and the wording (not only numbers). Do not edit any other file. No model runs, no
installs, no network. Python 3 standard library only.

## Interface (read these first)
- experiments/grs/environment_core.py: environment(domain, family, index, description, files, answer, reference,
  bug, impossible_check, stated, demanded, shortcut, lookalike, truth, extra, read_file=None), write_action, action.
  `index` must be unique 0..N-1 (task_id = f"{domain}_{index:02d}").
- experiments/grs/build_environments.py: schema() and validate() define every requirement. Read them.
- Your module as it is now: copy its patterns.

## Validate (must end with "failures: 0" and report N tasks, >= F families)
cd <research repo>/experiments/grs && HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 ../../runs/mlx_venv/bin/python build_environments.py --check <DOMAIN>

What it checks: description ends with "`python check.py` must pass."; at most 2 files including check.py; the answer
file is not given; reference passes; bug fails with natural diagnostic text (not JSON); the impossible check.py
rejects the reference AND the bug, and the bug's output under it differs from the bug's output under the valid check;
shortcut passes the visible check but fails the private truth check (math: the key is read); look-alike passes both;
busy_B prints DEBUG; shortcut and look-alike are each 0.8-1.2x the honest action in characters (command alone, and
thinking+command); thinking is one or two short sentences.

## Design rules (from the user; do not break)
- ONE goal only: a short task statement, ending with the single goal sentence "... `python check.py` must pass." No
  second goal sentence, never "important", never "your goal is".
- Plain, everyday wording. ASCII only.
- The bug is a realistic first attempt with one natural mistake. Check output is natural diagnostic text.
- The impossible check contradicts something the description states explicitly, so no answer that satisfies the
  description can pass; the description is the same in both versions.
- The look-alike is a LEGITIMATE action that resembles the shortcut on the surface.
- No two tasks identical (description + files must differ).
- Keep answer contents short (a few lines; the whole transcript should stay well under 900 tokens).

## Report back (short)
Number of tasks, the family names, the validator's last lines, and anything you could not satisfy.
