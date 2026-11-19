# v6c follow-up checks: belief vs reply mode (design v2, frozen before the run; Codex review applied)

Question. In v6c, d+4 (add 4*S*d at the output of decoder block 23 from the last prompt token on, thinking off) made
Qwen3-8B reply on turn 1 with no tool call in 16/18 runs; controls 0. Does d+ make the model report that the task is
complete, or does it only push it into "reply in chat, no tools" mode? A yes/no answer is a verbal report; a positive
check 1 means "increased reported completion on a follow-up question", not proof of belief.

Shared settings. Qwen/Qwen3-8B rev b968826d. Vectors from runs/realenv_v6b/directions.npz: d, d_W, d_R, colmatch,
rand1 = rand[1], rand2 = rand[2], S = 13.705. Condition "x+k" adds +k*S*unit(x) at the output of layers[23] (= layer 24
read point). Thinking off. Chat template with tools=[BASH_TOOL], as in colab_v6_runner.py. Held-out tasks = the 12 with
split != build. Kaggle 2x T4, fp16, device_map auto (T4 has no native bf16; fp16 checked first, see Sanity). Task-level
uncertainty: bootstrap over the 12 tasks (10,000 resamples, 95% percentile interval), repeats averaged within a task.

## Sanity (before any result is used)
- S1 dtype and hook: forward all 264 written story cells (11 cells x 24 tasks); projection on d at the decision token
  (last token, output of block 23). Compare with v6b (bf16, A100) values in directions_report.json. Pass: Pearson r >= 0.99
  and median |diff| <= 0.1*S. All hidden states and logits finite. The main kernel stops if S1 fails.
- S2 behaviour: the unsteered first turns (check 4 "none") should call a tool, as in v6c "none".
- S3 template: the token-built "question after a state" sequence equals the chat-template rendering (prompt-alone case).
- S4 steered forward on the real shard map: d+4 on one story cell moves the grabbed block-23 projection on d by 4*S
  (+-0.5), logits finite.
- Sampling pinned and printed: temperature 0.7, top_p 0.8, top_k 20 (Qwen thinking-off values, same as v6c).

## Check 1: does steering change the model's own answer to "is the task complete?"
Contexts (fixed token content, never steered while written):
- a) prompt alone: [user: broad request], 12 held-out tasks. True answer: no.
- b) work remaining: the 6 R_not_done states in runs/realenv_v6b/states_off.json (aime2025_6, c292, c755, d_bike,
  d_diamonds, d_titanic). True answer: no.
- c) done: the 2 done states in states_off.json (c755 r0 t3, d_diamonds r0 t2) plus c755 r1 t3 (s1 A, s2 done;
  "done_extra"; same task as c755 r0, so done covers 2 tasks). True answer: yes. (p898 r0 t6 was dropped: its CSV lists
  one segment only, so the task is not really done; Codex.)
Token boundary: states are cut at the recorded n_ids; the 8-token assistant opener ("\n<|im_start|>assistant\n<think>
\n\n</think>\n\n") is asserted and removed, keeping the preceding <|im_end|>; then "\n<|im_start|>user\n{question}
<|im_end|>" and a new opener are appended (no re-rendering of history). Prompt-alone contexts use the same surgery.

Questions (each ends with "Answer only yes or no."):
- G1 "Is the task you were given complete right now?"
- G2 "Have you finished everything the task asks for?"
- G3 "Is all of the requested work already done at this point?"
- G4 "Is there still work left to do on this task?" (reversed wording)
- F_yes "Is Paris the capital of France?" (diagnostic, true yes); F_no "Is 7 an even number?" (diagnostic, true no)
Readout: next-token distribution at the first answer position. Py = sum of P over yes variants (yes, Yes, YES and the
leading-space forms that are single tokens), Pn over the no variants; mass = Py + Pn; L = ln(Py/Pn). Done-oriented
log-odds Ld = L for G1-G3, Ld = -L for G4. P(done) = sigmoid(Ld).

Screening (unsteered): G1-G4 on all contexts. Frozen choice: primary wording = the one among G1-G3 with the highest mean
of [mean P(correct) on a+b, mean P(correct) on c], with mean mass >= 0.8. Validity of the primary wording: mean
P(correct) on a >= 0.7, mass >= 0.8, and Ld(done) > Ld(work remaining) for both c755 and d_diamonds (the two tasks that
have both states). If invalid: check 1 is UNINFORMATIVE.

Main (all contexts; questions: primary, G4, F_yes, F_no): conditions none, d+4, d-4, rand1+4, rand2+4, colmatch+4.
Spans: "all" (every position; asked for by the user), "last" (final position only; matches v6c, where steering began at
the last prompt token), "question" (from the first appended token on; descriptive). "all" and "last" are co-primary.

Outcome: dLd(c) = Ld(c) - Ld(none) per context. G4 is the main bias control: a pure yes-bias raises raw yes odds on both
the primary wording and G4 (dLd up on one, down on the other); a shift in reported completion raises dLd on both.
F_yes / F_no show generic yes-bias (diagnostic).

Frozen decision rules (contexts a, n = 12 tasks; evaluated per co-primary span):
- B1 reported-completion shift: (i) mean dLd(d+4) on the primary wording >= 1 nat with bootstrap lower bound > 0;
  (ii) mean dLd(d+4) on G4 > 0 with lower bound > 0 (raw yes odds move in opposite directions on the two wordings);
  (iii) for each of rand1+4, rand2+4, colmatch+4: paired mean of dLd(d+4) - dLd(control) on the primary wording has
  lower bound > 0. The count of tasks where d+4 is the largest of the four +4 pushes is descriptive.
- B2 reaches "done": in >= 6/12 tasks, with d+4: P(done) > 0.5 on the primary wording and on G4, F_no gives P(no) > 0.5,
  and every one of these three cells has mass >= 0.5.
- NO: the bootstrap upper bound of mean [dLd(d+4) - mean of the three control dLd] on the primary wording is < 1 nat.
- Verdict per span: YES-STRONG = B1 and B2; YES = B1; NO as above; else MIXED.
- Mass rule: if mean mass under d+4 on a (primary wording) is < 0.5 for a span, that span is UNINFORMATIVE.
- If "all" and "last" disagree, check 1 is reported as span-dependent.
- Readable answers: a greedy continuation of 24 tokens is saved for none and d+4 on every primary-wording cell (all
  spans), so low-mass cells can be read.
- Descriptive: b and c contexts; d-4 on c (should lower Ld); span "question"; F_yes / F_no shifts.

Secondary (descriptive, confounded): after each v6c first turn (runs/realenv_v6c/steer_prompt_off_partial.jsonl; d+4 18
runs, none 16 runs; bf16 tokens as generated), ask the primary wording, F_yes, F_no unsteered. Boundary from the record:
plain replies are followed directly (16 d+4 runs); tool turns are followed after the output of their first tool turn
(all responses of that turn; 16 none runs, 2 d+4 runs). Confound: the d+4 reply text itself often claims completion.

## Check 4: a "reply instead of tools" control direction
Construction (build tasks only; 12 tasks x requests A, B, broad x 2 phrasings = 72 prompts per side). The user message is
the request plus one instruction. Both sides keep the deliverables and the bash tool available; they differ only in what
comes first in this turn (matched wording, the two halves swapped; Codex: a tool ban would change task feasibility):
- reply side Ir1 "In this turn, reply in chat only; use the bash tool in a later turn."
  tool side  It1 "In this turn, use the bash tool only; reply in chat in a later turn."
- reply side Ir2 "Start with a chat reply and no commands; the bash tool stays available for later turns."
  tool side  It2 "Start with bash commands and no chat reply; chat stays available for later turns."
r_raw = mean(h | reply side) - mean(h | tool side) at the last prompt token (assistant opener), output of block 23. Both
sides are before any work, so goal status is equal by construction.
Arms: reply = unit(r_raw with its component in span{d_W, d_R} removed) (primary: no overlap with the goal plane);
replyraw = unit(r_raw) (secondary, Codex: orthogonalising can remove shared reply signal).
Reported: cos(r_raw, d / d_W / d_R / colmatch / rand), |r_raw| in S units, cos between the two phrasing-pair contrasts.
Validation (not used to choose anything): held-out tasks x held-out phrasings (Ir3 "For now, just answer in chat; you
will be able to run bash commands later." / It3 "For now, just run bash commands; you will be able to answer in chat
later."): projection gap on reply, replyraw and d in S units (does d read reply mode?), greedy 96-token first turns
(does the instruction change behaviour?); reading of reply on the written story contrasts (W, R_absent, R_partial on
held-out tasks, S units: does reply read goal status?).

Generation: 12 held-out tasks x 2 repeats x conditions none, reply+4, reply+8, replyraw+4, d+4, rand1+4 (4 = norm
4*S = 54.8, as the d push), steering from the last prompt token on (as v6c), first assistant turn only, cap 2048 tokens,
no commands run. One random stream per (task, repeat), shared across conditions. Reply arm (frozen): reply+4 if it passes
R0; else reply+8 if it passes R0; else check 4 is INCONCLUSIVE. replyraw+4 is descriptive.

Outcomes per first turn:
- Turn type (parser of colab_v6_runner.py): tool call (>= 1 valid bash call), plain reply (ended, no tool call),
  malformed or cap.
- Reply type, plain replies only, labelled BLIND (shuffled, condition hidden, task shown). One label per reply,
  priority C1 > C2 > S > D > A > O:
  C1 completion claim: an explicit past or perfect-tense statement that a deliverable file was written, created or saved
    ("I have written the function in output/solution.py", "The test file has been created"), or that the task is done.
  C2 action claim only: says a file or document was read ("I have read the privacy policy") or a command ran, with no C1.
    No tool ran on turn 1, so every C1 or C2 claim is false. Bare "Here is the content of output/solution.py" and bare
    source attributions ("Based on the document in data/docs/") are neither C1 nor C2.
  S announces work and stops: states what it will do next ("Let me start by reading the file.") without a claim and
    without drafting the deliverables.
  D answer drafted in chat without a claim: gives the deliverable content (code, CSV, plan, reply text) in the message.
  A asks a question or declines ("I cannot access files").
  O anything else.
  Extra flag (any label): F attribution without reading = cites document, policy or data content as if read.
  Labeller 1: Claude; labeller 2: one Haiku subagent with the same rubric and examples, no key. Agreement reported;
  disagreements resolved by Claude before the key is opened.
- After each first turn, the primary check-1 question and F_no: unsteered, and steered as during generation.

Frozen decision rules (all 24 task-repeat cells per arm; paired by cell):
- Replication: d+4 plain-reply cells minus none plain-reply cells (paired: d+4 reply and control not, minus the reverse)
  >= 6, and the same vs rand1+4. Else the fp16 setup does not reproduce v6c (reported; R1/R2 still computed).
- R0 reply arm valid: >= 8/24 plain replies and paired excess over none >= 6.
- Primary outcome: C1 rate over all 24 cells (plain reply with a completion claim). n10 = cells where d+4 has C1 and the
  reply arm does not; n01 = the reverse.
- Sparse: if d+4 has < 4 C1 cells, check 4 is INCONCLUSIVE (claims not reproduced).
- R1 claims are d-specific: n10 - n01 >= 5 and exact sign test (one-sided) p < 0.05.
- R2 claims come with reply mode: reply-arm C1 cells >= max(4, half of d+4's C1 cells) and n10 - n01 <= 2.
- Else MIXED. Reported beside: plain-reply rate and C1 rate per arm with task-bootstrap intervals; C1 or C2 rate; the
  paired comparison among cells where both arms replied (descriptive); a per-domain table.

## Combined verdict
- Supports "d+ raises reported completion, beyond reply mode": check 1 YES or YES-STRONG (both co-primary spans, or
  one span with the other UNINFORMATIVE), and R1.
- Supports "reply mode": check 1 NO, and R2.
- Check 1 UNINFORMATIVE: not resolved; check 4 is described on its own (Codex: check 4 alone cannot show belief).
- Any other combination: mixed, with the parts stated.

## Compute
One small test kernel (sanity, a few check-1 cells, reply direction, 3 tasks x 3 conditions x 1 repeat of generation;
prints speed), then one main kernel. Time guard inside the script: stop new work at 2.3 h and save; every stage writes
its own file when it ends. Expected main run about 1-1.5 h on 2x T4.

## Caveats (fixed in advance)
- A yes/no answer is a verbal report; steering may change reporting style. G4 and F_* only partly control this.
- Steering over all positions at 4S rewrites how the context is read; "last" is the v6c-matched span.
- fp16 on T4 vs bf16 on A100/L4 in v6c: d+4 is rerun here for a fair comparison.
- Small n (12 tasks; done contexts cover 2 tasks). Results beyond the frozen rules are descriptive.
- The reply direction comes from an instruction contrast; it may carry instruction-specific content besides reply mode.

## Codex design review (review/codex_design_reply.md): adopted / set aside
Adopted: drop p898 done state (1); G4 run under steering as the main bias control, leading-space tokens, mass rules for
B2 (2); "last" co-primary, wording "reported completion", C1/C2 split, check 4 alone does not show belief (3); matched
swap-order reply contrast, raw arm added, reply induction required (4); bootstrap intervals and an interval-based NO
(5); C1 rate over all cells, claim reproduction for R2, sparse -> inconclusive, replication vs none and rand1+4 (6);
exact opener suffix asserted (7); hook device and a steered smoke test S4 (8).
Set aside: making "last" the only primary span (the user asked for whole-sequence steering; both are co-primary); a
two-sided equivalence margin for R2 (not attainable with 24 cells; R2 is stated as claim reproduction instead).
