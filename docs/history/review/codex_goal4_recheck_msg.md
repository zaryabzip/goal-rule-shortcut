Read-only recheck, please. You reviewed goal v4 (experiments/standing_signal/review/codex_goal4_reply.md). I rewrote
experiments/standing_signal/goal4_src.py and analyze_goal4.py and updated build_goal4.py (editable file per task) and
pack_goal4.py (TODO shard list). Fix summary: end of experiments/standing_signal/TESTS3_DESIGN.md ("Goal v4, no SAEs").
Per the user's agreed criteria, S1 stays a verdict but is labelled "held-out directional consistency" with your noise
caveat printed next to it (meaning is judged by B1/B2); this is a deliberate choice, not an oversight.
Check: (1) each of your 8 points is fixed or stated as a limit; (2) new bugs in the rewritten kernel: the abort check
(cached vs recomputed, with the request cut and a multi-token append), trusted() scoring copies, multi-call parsing and
the budget, the abl_size hook, removal logging, deadline handling, the TODO shard; (3) anything that would crash on
Kaggle or silently give wrong numbers. Do not edit files. Short list, blocking first.
