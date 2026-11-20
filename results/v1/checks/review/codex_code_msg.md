Read-only code review. Report only real bugs or mismatches with the frozen design that would make results wrong, crash
the kernel, or waste GPU time. Numbered points, each with the fix. No style comments, no widening.

Design (frozen): <research repo>/runs/realenv_v6c_checks/DESIGN.md
Kernel template: <research repo>/runs/realenv_v6c_checks/work/v6c_checks_template.py
(__MODE__ and __BLOB__ are filled by work/make_kernel.py; the blob is built by work/build_inputs.py).
Reference runner whose logic it must match (hooks, template, parser, sampling):
<research repo>/experiments/realenv/v6/colab_v6_runner.py

Runtime: Kaggle 2x T4, transformers 5.x, torch 2.1x, Qwen3-8B fp16 with device_map="auto" (layers split over cuda:0 and
cuda:1), sdpa attention. Batches only contain rows with identical token lists (no padding). Check in particular:
steering hook placement/devices/start positions, the KV-cache generation loop (positions without explicit position_ids),
the token surgery in with_question, the yes/no readout, the reply-direction construction, the time guard, and whether
each stage's saved output is enough for the frozen analysis in DESIGN.md.
