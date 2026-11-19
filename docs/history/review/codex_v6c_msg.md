Review before a Colab A100 run (read-only; defects only, file:line, severity; be concise). Repo: current directory.

Context: run v6b (notebook experiments/realenv/v6/colab/realenv_v6.ipynb, runner experiments/realenv/v6/colab_v6_runner.py) finished.
Its read-out worked; its steering at 2 x S was inconclusive (analysis and your review: runs/realenv_v6b/analysis/codex_steer_reply.md;
per-cell table runs/realenv_v6b/analysis/steer_table.txt). Earlier toy steering only worked at +4 sd (+2 sd showed nothing).

New: a steering-only rerun "v6c": notebook experiments/realenv/v6/colab/realenv_v6c_steer.ipynb (built by build_colab_v6.py; its
settings cell is the V6C string there) with runner changes in colab_v6_runner.py: SOURCE_DIR copies v6b's directions.npz and
untouched runs into a fresh OUT_DIR; conditions carry a dose (cond_vec parses 'd+4'); repeats for prompt (off 2, on 1) and branch
(2) steering with rep in the pair key (paired seeds across conditions within a rep); STEER_TASKS=all (prompt steering on all 12
held-out tasks); BRANCH_KINDS=R_not_done and STATE_PER=run (one 'work remaining' moment per untouched run); CONT_CMDS=6.
Conditions: none, d+4, d-4, rand1+4, rand1-4, colmatch+4, d+6, d-6.

Check: (1) the new code paths (copying, dose parsing, rep keys and pairing, state selection per run, resume keys) for bugs;
(2) whether v6b's saved untouched runs and states are reused correctly (same data blob? token ids, snapshots, prompts must match
v6b's: v6b ran runner ae2176c6 with the same set.json); (3) whether this design can answer "does pushing the goal-met direction
change stopping / false-done / continuing beyond random and the match control" with these n and doses, and anything cheap that
would make it more decisive without a big time cost (the user wants speed). Blockers first.
