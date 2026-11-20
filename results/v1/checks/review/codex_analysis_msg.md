Read-only check of an analysis before it is reported. Report only real errors (wrong numbers, wrong application of the
frozen rules, wrong or overreaching interpretation) and real gaps. Numbered points, each with the fix. No widening.

Frozen design: <research repo>/runs/realenv_v6c_checks/DESIGN.md
Kernel (as run, main mode): <research repo>/runs/realenv_v6c_checks/kaggle_main/v6c_checks_main.py
  (large base64 blob on one line near the top; skip it). Outputs: runs/realenv_v6c_checks/out_main/ (c1_screen.json,
  c1_main.json, c1_v6c.json, c4_gen.jsonl, c4_post.json, reply_dir.json, reply_valid.json, s1.json, s4.json, meta.json, log).
Analysis script: runs/realenv_v6c_checks/analysis/analyze.py -> analysis/results.txt; extra tables:
  analysis/descriptive_extra.txt. Blind labels: analysis/labels_final.json (= labels_claude.jsonl), second labeller
  analysis/labels_haiku.jsonl, key analysis/blind_key.json, rubric analysis/label_rubric.md, blind file
  analysis/blind_replies.md (code blocks shortened). Note: Claude labelled after seeing the Haiku labeller's short summary
  (its C1/A ids and F ids), so agreement on those items is not independent; S/D labels were done blind to Haiku's.

Draft interpretation to check:
1. Sanity: fp16 on 2x T4 matches v6b bf16 projections (S1 r = 0.9997, median |diff| 0.22 = 0.016 S, 264 cells); steering
   hook verified (S4); template surgery verified (S3). d+4 replicates v6c: 23/24 first-turn plain replies vs none 0/24,
   rand1+4 2/24.
2. Check 1 (prompt-alone, primary G3, 12 tasks): no increase in reported completion under d+4. dLd(d+4) = -1.13
   [-3.00, +1.23] (span all), -2.53 [-4.56, +0.03] (last); on the reversed wording G4, d+4 drives "yes, work is left"
   to ~1.00 (dLd -10.6). B1 fails; the frozen NO rule is not met (upper bound of d+4 minus mean control = 1.81 nats for
   all, 1.10 for last), so the frozen verdict is MIXED for both spans. Descriptively, d+4's yes/no pattern (G4 -> yes,
   F_yes -> yes, F_no -> more no) is shared by colmatch+4, which does not cause replies, and d-4 moves the other way;
   this looks like an answer-sharpening axis, not reported completion. In the work-remaining states the unsteered model
   already says "done" (P >= 0.9 in 5/6), so those contexts have a ceiling; d-4 lowers P(done) there.
3. Check 4: reply direction (matched swap-order instruction contrast; cos with d 0.08, d_R 0.12; held-out gap 4.0 S;
   reads story R_absent 0.4 S vs d 3.2 S). Reply arm reply+4: 19/24 plain replies (R0 valid). C1 completion claims:
   d+4 8/24 (all coding and maths cells), reply+4 0, reply+8 0 (23/24 replies), replyraw+4 0 (23/24 replies);
   paired n10 = 8, n01 = 0, sign p = 0.0039 -> R1 (claims are d-specific). In the same coding/maths tasks the reply arms
   draft code or hypothetical answers without claims (D/S).
4. Combined (frozen): mixed (check 1 MIXED, check 4 R1). Reading: d+ does more than generic reply mode (it adds false
   completion claims in coding and maths), but when asked directly before any work, the model does not report the task
   as complete under d+. Descriptive post-turn data: after d+4's own support drafts, the same question gives P(done)
   0.06 unsteered vs 0.94 under continued d+4 steering (reply-arm drafts: ~0.45 both ways), but G4 was not asked
   post-turn, so a yes-bias cannot be excluded there.
Check especially: whether the frozen rules were applied as written; whether "MIXED" vs "NO" is right; whether point 2's
"answer-sharpening" reading is supported; anything in the kernel outputs that contradicts the numbers above.
