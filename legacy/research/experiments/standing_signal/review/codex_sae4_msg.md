Read-only design review before a Kaggle run, please. Repo: this folder.
Goal of the run: does Qwen3-8B keep a standing signal of the GOAL (the end result the user asks for) over the agent's
later work, consistent across truly different domains? Judged at the field standard (held-out domains vs a matched
unrelated control); look-alike checks are characterization only.
Files:
- experiments/standing_signal/build_sae4.py: 50 tasks, 5 domains x 10 (coding: all tests pass; ML: a validation metric
  reaches a target; finance: next year's budget reaches a surplus; science: a model fits lab data above an R2 target;
  engineering: a design meets a load/loss/energy target). User message = request (end result) + a needed fact (no
  instruction, not in any file) + an irrelevant remark (length matched), all 6 orders = 300 transcripts. Agent turns are
  scripted but every command runs for real; each run falls short at least once, then reaches the goal.
  Output summary per task: runs/standing_signal/sae4_spans.txt (read it).
- experiments/standing_signal/sae4_src.py: Kaggle kernel (from sae3_src.py, already run successfully for v3): clean /
  request cut / fact cut / irrelevant cut (cut = span hidden from all later positions in every layer by a bool
  attention mask); residuals after layers 18, 27 over the region (after the third tool output); SAE feature means per
  token class; NEW: raw residual means over content positions (sae4_raw.npz).
- experiments/standing_signal/analyze_sae4.py: frozen analysis; docstring has the two primary bars (SAE features RN,
  hidden-state footprint shares) and the characterization.
Please check, and list every issue (blocking first, with the exact fix):
1. Leaks: is any fact's information visible in files or tool outputs before the agent uses it? Is the goal's pass
   mark visible anywhere besides the request and the final reply?
2. Is each task's story true and coherent (the scripted step follows from what the agent has seen)?
3. Confounds between request, fact and irrelevant spans (length, position, wording), and whether the irrelevant remark
   is a fair matched unrelated control.
4. The two primary bars: power, a null that must fail, circularity (selection vs scoring), LODO correctness, the
   permutation. Is the hidden-state leg (top-5 SVD of unit footprints, share request vs share irrelevant) sound, or does
   it pass trivially when one footprint is just less noisy?
5. Kernel: correctness of the new raw-means block; memory (region 233-470 tokens, mean 325; 300 x 4 conds x 2 layers
   fp16 held in CPU RAM; Kaggle ~29 GB).
Do not edit files. Reply as a short list.
