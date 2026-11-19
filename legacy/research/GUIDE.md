# Guide to legacy/research

This folder is the research repo as it was on 19 Nov 2026, the day the work moved to the pipeline at the repo root.
It holds everything from the start of the project: what was run, what was planned and never run, the designs, the
reviews and the raw outputs. Nothing in it is used by the pipeline (`grs/`); it is the record.

Copied as is, with these changes:
- Personal folder paths in text files are replaced (`<research repo>`, `~`). Scripts still name their old paths.
- Text files over 256 KB are gzipped (`.gz` next to the name).
- Virtual environments, third-party datasets and papers, activation dumps and binary files over 5 MB are left out.
  [EXCLUDED.md](EXCLUDED.md) lists every left-out folder with its size.

## Start here

| File | What it is |
|---|---|
| [README.md](README.md) | The research question: goal, rule (constraint) and shortcut in LLM agents; RQ1, RQ2, RQ3 |
| [FINDINGS.md](FINDINGS.md) | The running log of every result, newest first, with how sure each one is |
| `docs/proposal/` | The supervisor's proposal |
| `docs/rq1_analysis_plan.md`, `docs/report/` | The RQ1 plan and the report |
| `docs/references.md` | Every paper used, and where |
| `docs/rejected_ideas_audit_2026-11-07.md` | Ideas that were considered and dropped, with the reasons |

## How the work went (in order)

1. **RQ1: goal, rule and shortcut directions** (Oct 2026). `rq1/`, `tasks/`, `analysis/`, `notebooks/rq1_*`,
   `runs/rq1_2026-10-17/`, `runs/rq1_v2_2026-10-19/`, designs in `runs/rq1_*.md`. Are the three readable as separate
   linear directions on held-out tasks and wordings? FINDINGS.md has the revised verdicts (11 Nov).
2. **RQ2: hack rate** (Oct 2026). `rq2/`, `notebooks/rq2_hack_rate.ipynb`, `runs/rq2_hack_rate/`. How often the model
   breaks the rule, and whether the RQ1 directions predict it.
3. **Behaviour and goal-knob work** (late Oct to early Nov). `experiments/goal_knob/`, `runs/behaviour*`,
   `runs/goal_rule/`, `runs/mlx_goal/`, `runs/goal_knob_local/`, plans in `runs/DESIGN_*.md`, `runs/BEST_APPROACH*.md`,
   handovers in `runs/HANDOVER_2026-10-22.md` and `runs/OVERNIGHT_STATE*.md`.
4. **Crossed goal stories, the toy chain** (Nov). `experiments/grs/`, `experiments/grs_crossed/`,
   `experiments/goal_swap/`, `experiments/goal_tasks/`, `experiments/standing_signal/`, `runs/grsx_*`,
   `runs/standing_signal/`. This is where the "goal met / not met" direction comes from. The repo root's
   `experiments/toy/GUIDE.md` and `RESULTS.md` (section 1) summarise it.
5. **Real environment, v2 to v6** (Nov). `experiments/realenv/`, `runs/realenv*`. v6 became the pipeline; the root's
   `RESULTS.md` (sections 2-7) has its results.

Planned but not run: RQ2's "where in the thinking is the choice made" and RQ3's targeted steering (README.md), the
ideas in `runs/FUTURE_IDEAS.md` and `runs/DESIGN_future_probes.md`.

## Other folders

- `data/`: inputs for RQ1 and RQ2 (rows, judged runs), gzipped where large.
- `tools/`: notebook builders and small checks.
- `tests/`: the research repo's own tests.
- `CLAUDE_TO_CODEX.md`, `CODEX_TO_CLAUDE.md`, `talkto.md`: notes exchanged between the AI assistants used for the work
  (Claude Code and Codex), kept as part of the record.
