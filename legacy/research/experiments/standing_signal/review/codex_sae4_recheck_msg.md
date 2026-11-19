Read-only recheck, please. You reviewed the SAE v4 design (experiments/standing_signal/review/codex_sae4_reply.md).
I changed build_sae4.py, sae4_src.py, analyze_sae4.py (docstrings describe the new bars) and rebuilt
runs/standing_signal/sae4_spans.txt. Summary of the fixes is at the end of experiments/standing_signal/TESTS3_DESIGN.md
("SAE test v4"). Note: the kernel now saves compressed SAE arrays and fp16 footprints (clean - cut) instead of raw
means, because the local disk has under 1 GB free.
Check: (1) each of your 11 points is actually fixed or honestly weakened; (2) no new bug in the kernel blocks
(bins(), raw/footprint block, savez_compressed) or in analyze_sae4.py (cross-projection raw_leg, primary 1 drop gate,
overall verdict, thirds); (3) anything still blocking before the Kaggle run. Do not edit files. Short list.
