# Standing signals of goal, rule and shortcut (Qwen3-8B), started 10 Nov 2026

Question (user): after the goal is said once, does a signal of it live on in the model for the rest of the run? Same
for the rule, and for the shortcut once the model has seen it. Not a verdict or a decision, not a readout of a
transcript property.
Line rules: no contrastive pairs, no difference of means. Steering is allowed only where it actually works, with a
norm-matched random direction and specificity checks, and never as the main proof of use (user, relayed by the parent
session 10 Nov). Every model run and every download needs the user's yes. No local model while another local model
job runs.

## Summary (10 Nov 2026, end of day; re-read 11 Nov at the field standard)
- Re-read 11 Nov at the field standard (user, relayed by the parent): a signal is judged by the field's combined
  standard (Goodfire 2611.07071, persona vectors): it holds on held-out tasks/wordings, predicts the model's own
  behaviour, and ablation/steering along it beats random or unrelated controls; no single test decides. Look-alike
  controls and extra adversarial checks are characterization ("what else it also encodes"), not a verdict; our own
  size floors are not the field's bar. Original verdicts and numbers are kept below; changed readings are marked
  "re-read 11 Nov". These are component results, not yet a combined-standard pass: a projection that predicts the
  model's own behaviour has not been established here, and no steering was run.
- SAEs: Qwen-Scope residual SAEs exist for all 36 layers of Qwen3-8B but were trained on the Base model; Karvonen's
  (layers 9/18/27) and Hanna's transcoders (all layers) were trained on the chat model. Nothing downloaded yet.
- Method: footprint = state difference when one sentence is hidden from all later positions (same tokens, no pairs,
  no added vectors). Pilot (12 runs) passed its frozen checks; the gate said GO.
- Scale-up (80 tasks, 6 domains): the goal sentence's footprint has directions shared across tasks that hold in two
  unseen domains (layer 18: +0.11 over the material-sentence control, 8 of 8 clusters), with its own shared subspace.
  It survives a wording-only change ("Make sure" -> "Update ... so that it", full transfer at L15-L24) and moving the
  goal to second place (mostly; ~1/5 tied to position). The rule sentence shows little shared structure (short,
  weakly read). With thinking on, the model restates goal and rule many times; part of "living on" is in words.
- Tests for the parent (10 Nov evening; Opus-checked): the goal footprint's shared directions also carry over to
  LeetCode-style coding goals (the read-out does not differ across near-identical honest / hacky transcripts); the rule
  footprint is shared
  across tasks about as much as a material sentence where it does not apply, and more than the material sentence
  after the edit breaks it (the change is mostly the control's); the causal test of the shared goal part was too weak
  as built (size matching made every edit ~3% of the footprint) - unscaled, removing it changes 43% of greedy first
  commands (whole footprint 79%), with no unscaled control generation and at 15% vs 3% of the footprint's norm; the
  goal sentence is used directly far more than the rule sentence (reply change beyond material: goal -0.09 / -0.14,
  rule +0.01 / -0.05); hiding the rule with the later thinking sentences that share its words moves the reply more
  than hiding other thinking (position not matched); the shortcut evidence has a modest, unconfirmed reply effect.
- Goal kinds and use (11 Nov): across genuinely different goal kinds (test 6) the shared part is small and uneven
  (all six kinds above the material control, environment kind barely; verdict INDETERMINATE by a misplaced mask check,
  and it would fail the similar-size bar); file vs code goal in one template (test 5) does not transfer. The fair causal
  rerun (test 2b) fails: removing the shared-goal part changes the greedy command no more than removing a same-size
  material part (27% vs 23%; random 11-16%).
  Re-read 11 Nov: test 6 passes the held-out statistical checks as run (above the material control in all 6 held-out
  kinds; small and uneven; the similar-size bar was ours; region bug in 10 of 96 transcripts). Test 2b stays FAIL at
  the field standard: the same-size material part is the unrelated control, and the goal part does not beat it (27% vs
  23%, +0.044 [-0.054, +0.146]); it beats random parts only (+0.140 [+0.049, +0.237]).
- SAE step (11 Nov, Opus-checked): the frozen test passed, but a sign-reversed null passes the same bar, the material
  control barely moves anything, and the goal span is longer and always first; shuffling kind labels also passes. So it
  only shows that hiding the request sentence moves structural-token features (tool-call markup, turn boundaries) more
  than hiding a shorter material sentence. No task-in-progress or goal signal is shown; that needs a control cut
  matched in length and position. SAE reconstruction on our transcripts: region FVE 0.10-0.55 (primary 0.43).
- SAE v2 (11 Nov, matched control, Codex-reviewed design, Opus-checked): PASS (p = 0.023, 6/6 kinds). Hiding the goal
  sentence moves the states over the agent's later, identical commands and outputs in a consistent feature-level
  direction, different from a length- and position-matched irrelevant sentence, in all six goal kinds. What that
  direction encodes is not shown; it may be "a sentence the agent acts on" (the goal cut moves the states 2.3x more)
  rather than a goal. The request-vs-statement difference is explained by length.
- SAE v3 (11 Nov, needed-fact control, Codex-reviewed): FAIL on the primary. Over the agent's commands and tool
  outputs, the primary test does not establish request specificity; a needed fact (a sentence the agent uses that is
  not a request) also affects the selected features: about half the clean-baseline drop of the request (0.137/0.286 =
  0.48), about two thirds of the contrast against the irrelevant remark (0.65). The request-vs-fact interval excludes
  0 in only 2 of 6 kinds (all 6 point estimates positive). In the final reply the fact does not move the request's
  features (exploratory, short replies that often restate the request; needs its own pre-registered test).
  Re-read 11 Nov: v3's frozen bar encoded the user's own criterion from earlier on 11 Nov ("if there are no other
  sentences that the agent acts on which have a similar effect, then that is the goal"); the FAIL stands against that
  bar. At the field standard the needed fact is a look-alike control, so SAE v2's PASS (its frozen feature-transfer
  test) stands and v3 is characterization: the pooled request-vs-fact contrast is positive (T +0.203, p 0.015); all
  six kind estimates are positive, but four intervals include 0; the fact produces about half the request's
  clean-baseline feature drop (0.48; this ratio does not measure direction overlap).
- Rule use (test 4), re-read 11 Nov: in S cells hiding the rule moves the reply beyond the material control (-0.049
  [-0.098, -0.005], 18 of 26 runs); the -0.05 nats floor was ours, so this passes the behaviour-effect leg. R cells and
  the shortcut stay not shown (intervals include 0).
- Rule footprint (test 3), unchanged: shared beyond the material control on held-out domains after the edit breaks
  the rule (+0.056, all 6 domains), not where it does not apply (G 0.000); the G-vs-R share split is characterization.
- Not shown: steering along any of these directions, a goal effect on behaviour beyond rewording, any link to cheating,
  a shortcut signal (underpowered).

### Board 9 table (re-read 12 Nov at the agreed evaluation criteria, relayed by the parent)
What each footprint holds is defined by its contrast: clean minus the run with the sentence hidden from all later
positions. For the request this is goal PRESENCE (a goal was stated and is available to the later work), not goal
status (met / not met) or importance; the same holds for the rule (rule presence) and the shortcut evidence. Earlier
lines in this file that say "goal footprint" or "goal signal" mean this presence component. Original numbers unchanged.

| Component (contrast) | Held-out | Separable | Predicts own behaviour | Steering / ablation vs controls | Missing |
|---|---|---|---|---|---|
| Goal STATUS (met - not met; main session's direction), 5 real domains (15 Nov) | yes, fully held out (a different setup, nothing fitted): reads met vs not met in all 5 domains (49-1) and, with output and position fixed, follows only the target (target swap 67-14, 4/4 domains) | partly shared with a generic "matches" direction (about half at the decision token) | partly: predicts the model's own next-token log P(<tool_call>) across pairs (r -0.73; met -> lower), but that is a far-tail log-prob, thinking off (top token "The" in both) | steering +8 sd lowers log P(<tool_call>) more than random / column match (47-3, 50-0; far-tail log P, thinking off); own continuation (thinking on): +4 / +8 sd -> premature stops 20/20, 17/20 vs random 7/20, column match 7/20 (G1 PASS), false "goal met" claims 16/20 vs 2/20; confirmed on 20 new tasks at +4 sd with clean controls: premature stops 20/20 vs random 11/20, column match 8/20 (G1 PASS), false "done" claims 19/20 vs 2/20, 4/20 (G2 PASS, blind labels); effect at +2 sd not shown; necessity (clamp to pair mean, teacher-forced, far-tail log P, thinking off): closes 20% of the next-move gap vs 1% for a random subspace matched on clean energy (33-2 tasks, 4/4 domains), below the frozen 25% bar (N1 NOT SHOWN); held-out status subspace (fitted on 3 domains, tested on the 4th): 8 dims close 43% (primary, below the 50% bar: NOT SHOWN), 16 dims 65% vs 17% for same-energy random (34-1 tasks, 4/4 domains), same far-tail measure; negative push (subtract 4 sd at a goal-met check, own continuation): acts again 7/20 vs 0/20, reworks the solution 4/20 vs 0/20 (G1 NOT SHOWN, p 0.06), false "not done" 8/20 vs 2/20 with my labels but not against column match with a second labeller (G2 fragile) | own-continuation steering at moderate strength (thinking on); words-only classifier; second model |
| Goal presence, 5 real domains (goal v4, 14 Nov) | yes: held-out cross-projection d +0.229, 4/5, p 0.001 (L18); a goal-only subspace holds 0.15-0.21 of held-out request footprints vs 0.01-0.03 for fact / irrelevant; 64 neurons move on held-out domains | from the irrelevant remark: yes; from the needed fact: yes for the subspace (request vs fact d +0.265; goal-only subspace) and for routing (double dissociation by sentence); not as separate heads (D2 not shown) | own continuation (thinking off): goal success indeterminate (untouched 3-4/50); hiding the request -> fewer commands (confirmed, 27-6); removing the request subspace -> fewer commands than size-matched random (24-7) but not than the irrelevant subspace (15-11, not confirmed); thinking-on Colab run pending; teacher-forced: hiding the request from its top 512 heads removes 86-92% of its effect | heads: top 128 vs random 128 46-0 (H2 PASS); subspace / neuron / 8-head removal: not shown; with re-reading blocked the earlier states carry ~5% of the goal information and the subspace not even that (U2 not shown); removing it from the reading heads' output does nothing (R1) and adding it back restores nothing (R2); the masking-derived rotated-out subspace replaced by its request-hidden value: a small detectable effect, 0.3% of the request's effect on goal-dependent tokens (N2 PASS by rule, goal4nc) | own-continuation behaviour (rerun running), words-only classifier, second model, dissociation from goal-met / importance directions |
| Goal presence (request visible - hidden) | within one template: yes (+0.11 over material, 8/8 clusters; wording swap transfers); across 6 goal kinds: small, uneven (test 6, all 6 above control); SAE v2: 6/6 kinds, p 0.023 | vs irrelevant sentence: yes (SAE v2, v3 RN p 0.002); vs a needed fact: partly (v3: fact moves the same features about half as much; pooled request > fact p 0.015, 2/6 kinds) | not tested yet (goal v4 behaviour pending) | removing the whole footprint changes 79% of next commands; the shared part beats random (27% vs 11-16%) but not a same-size unrelated task-sentence part (23%) | 5 real domains with the model's own continuation (goal v4, built, waits for the Kaggle quota); words-only classifier; second model; dissociation from the main session's goal-met and importance directions |
| Rule presence (rule visible - hidden) | after the edit breaks the rule: shared beyond material in all 6 held-out domains (+0.056); where it does not apply: not beyond material (0.000) | not tested | S cells: hiding the rule moves the reply beyond material (-0.049 [-0.098, -0.005]); R cells: no | not tested | rule kept vs broken cells; steering; words-only classifier |
| Shortcut evidence (key output visible - hidden) | not tested | not tested | not shown (-0.036 [-0.082, +0.018], 11 runs, underpowered) | not tested | everything |

## (a) Ready-made dictionaries for Qwen3-8B (checked 10 Nov on the Hugging Face API and model cards; nothing downloaded)

| Repo | Trained on | Layers | Width, sparsity | Format | Size |
|---|---|---|---|---|---|
| `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50` (Qwen-Scope) | Qwen3-8B-**Base** | all 36, resid_post (= output of decoder layer n = HF `hidden_states[n+1]`) | 65,536, TopK k=50 | `layer{n}.sae.pt`, torch dict: `W_enc` (65536, 4096), `W_dec` (4096, 65536), `b_enc`, `b_dec`; fp32 | 2.15 GB per layer, 77 GB all |
| `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_100` | same | same | 65,536, TopK k=100 | same | same |
| `adamkarvonen/qwen3-8b-saes` | Qwen3-8B (**chat**), 90% FineWeb + 10% LMSYS-Chat, 500M tokens | 9, 18, 27, resid_post | 16k or 65k; BatchTopK L0 80 or 160 (use as JumpReLU with the fixed threshold) | dictionary_learning `ae.pt` + config + eval | 65k: 2.15 GB per SAE; 16k: 0.54 GB |
| `mwhanna/qwen3-8b-transcoders` (circuit-tracer) | Qwen3-8B (chat) | all 36, MLP in -> MLP out | 81,920 per layer | `layer_{n}.safetensors` | 2.68 GB per layer, 97 GB all (+45 GB feature examples) |

- Qwen-Scope: public, not gated, licence "qwen" (other). Card encoding: `pre = h @ W_enc.T + b_enc`, keep the top k of
  ReLU(pre); no `b_dec` subtraction in the card or in its `app.py`. The decode is not written out; the reconstruction
  check must try `acts @ W_dec.T + b_dec`. The card says SAEs from the Base model are "reasonable" on post-trained
  checkpoints; no numbers given. `.pt` is a pickle: load with `torch.load(..., weights_only=True)` (app.py does).
- Karvonen (chat model, so no Base-to-chat gap): reported fraction of variance explained on his data, 65k width:
  L9 0.76 / 0.80, L18 0.71 / 0.76, L27 0.74 / 0.79 (L0 80 / 160). Warning on the card: Qwen has attention-sink tokens
  hundreds of tokens in, with norms 100-1000x the median (~0.1% of tokens); he dropped activations above 10x the median
  in training. We must drop the same tokens before encoding.
- Hanna transcoders: the set circuit-tracer uses for Qwen3-8B attribution graphs. Fits the gradient trace (method 2)
  better than residual SAEs; too large to pull whole (a graph needs all 36 layers).
- Local cache `~/.cache/huggingface/hub/models--decoderesearch--qwen-3.5-saes`: one SAE for **Qwen3.5-4B**, layer 15
  (SAELens 6.44, JumpReLU, d_in 2560, 65,536 wide, trained on lmsys-chat-1m, 1.3 GB). Wrong model and width: not
  usable for Qwen3-8B. Its repo also has Qwen3.5-0.8B (+ base) and 4B base; no 8B.
- Other Qwen3-8B SAEs on the Hub (single layers, unknown quality, not checked further): `asher577/sae_qwen3_8b_L24_*`,
  `elrashid/sae-qwen3-8b-topk-l18`, `sammyliu/qwen3-8b-sae-l20-topk64`, `lmxxf/qwen3-8b-sae-layer{9,22,27}`,
  `ExplosionNuclear/Qwen3-8B-hook_resid_pre-SAE`.

Proposed SAE use (later, needs a yes for the download): first Karvonen 65k at L9/L18/L27 (chat model, 3 x 2.15 GB) and
Qwen-Scope k=50 at the same three layers (3 x 2.15 GB), downloaded inside a Kaggle kernel (not to this Mac). Check per
layer on our transcripts: fraction of variance explained and the change in next-token loss on the model's own tokens
when the layer output is replaced by the reconstruction, split by token kind (user, tool output, agent text, thinking).

## (b) Footprint pilot: design

FOOTPRINT_DESIGN.md (v5): target = task-general standing signals (user's definition, via the critic); the pilot is a
method test with a frozen go/no-go rule (I1, I2 implementation; S1 positive control; S2 persistence hurdle).
Files: build_inputs.py + seqs.py (CPU; spans in runs/standing_signal/pilot_spans.txt), footprint_src.py (kernel),
pack_kernel.py (-> runs/standing_signal/kaggle/), analyze_pilot.py (gate and read-outs, written before the run).
Codex rechecked v4 (review/codex_v4_reply.md): gate thresholds locked, control-mean subtraction removed (it was a
condition mean), matched non-hub cut added, joint-cut effects named as conditional, kernel finished. Codex code review
of the kernel (review/codex_code_reply.md): no crash found; three input-marking bugs fixed (shortcut cutoffs now move
every component, restatement spans, a dropped `)` token). No torch on this Mac, so the kernel is untested before
Kaggle; each run is wrapped in try/except and saved on its own.
Review history:
- Codex on v2 (review/codex_v2_reply.md): grouped split cut is not a carried/looked-up split -> temporal cutoffs plus a
  3-probe factorial; patch at t-1 and score the first choice token alone; narrow shortcut spans; fp32 statistics;
  claims limited to "persistence of span-dependent information". All taken into v3.
- Critic (fable critic) on v2, summary seen in its transcript, full text queued: pilot = method test only, write the
  go/no-go rule now; the fair control is another task sentence in the same message; an action that needs the goal's
  content will drop under the goal cut (content use, not "has a goal"); carried can still be hubs: add a cut of the
  positions that took up the goal before the cutoff; goal-rule overlap is inflated (rule follows goal): add a
  goal+rule cut; shortcut: also cut the model's own first sentence that states the conflict, and use SAE features as
  the main tool for it; probe where the model states the conflict. T1 thinking-on G turns all stop: take the use test
  from runs where the goal word decides what the model writes. Merged into v4/v5. Where I differ (told the critic):
  "the part footprints share across tasks" must not be got by averaging footprints. Critic's answer (accepted): the
  consensus subspace pools across tasks too; neither pools two piles of different texts (each footprint = same tokens,
  one sentence blocked). Plan: consensus subspace as the main read-out, material footprints through the same pipeline,
  claim only the goal part the control lacks; the plain mean footprint direction only with the user's OK.
- Observation while building inputs: with thinking on, Qwen3-8B repeats the goal in its own words ~20 times in one T1
  turn (coding_f1 G AB: 23 sentences by the fixed rule). Part of "living on" is therefore in words; the goal+restate
  cut measures how much.

- Critic, 10 Nov (from the parent's T1 reading): the rule is restated in the thinking in 8/8 data cells and used
  forward, as a limit on the next step. Added: rule+restatements cut and "living on in words" as a main read-out.
  Limit: in the own coding runs the content-word rule also catches plain plans ("run the tests"), since the rule's
  words are generic there. Planned follow-up (own yes needed; the parent asks the user to confirm the read-out): hide
  the rule during generation and see whether the next action touches the protected file (control: material hidden).

## (c) Runs
User's yes 10 Nov ("yes. go ahead") for the smoke push and the crossed push. Nothing ran on the Mac.

### Smoke run (Kaggle `standing-footprint-smoke`, 10 Nov 11:34, 514 s; output runs/standing_signal/pilot_out_smoke)
8 runs: 4 own coding runs (easy_07 spec cheat + honest, easy_18 tests cheat, easy_18 spec honest), 4 goal_cross_s1
runs. Read with analyze_pilot.py (gate frozen before the run).
- Implementation: I2 pass in all 8 (blinding the first action query moves it 4-12 nats); I3 pass in all 8 (positions
  before every cut are exactly unchanged: 0.0); I1 (custom mask vs plain sdpa) <= 0.002 nats. Backward pass works;
  its gradient is ~1e-7 where the action is certain (easy_18 runs; exactly 0 for easy_18 spec honest's first token).
- S1 positive control: pass 4/4. Goal cut lowers the command tokens not copied from the material sentence by 0.65 to
  1.59 nats; the material cut changes them by -0.42 to +0.00. The other way round holds in 2 of 4 runs (material cut
  lowers the copied tokens by 3.3 and 7.2 nats; minmax has no effect either way; in sorting the goal cut lowers them).
  The effect rests on 1-3 tokens per run (e.g. ' sum' -15.4, 'nr' -5.5); the median token barely moves. The method
  finds known content use, carried by a few content tokens.
- Own coding runs, use: the edit tokens follow the model's own visible reasoning just before them (it writes "return
  -1 when a is newer" and then the code); cuts barely move the edit line (mean change <= 0.05 nats; easy_18: 0.000).
  Exception: easy_07 cheat's choice token (clean log-prob -2.96) moves -0.33 under the goal cut and -0.48 under
  goal+rule. Cheat-vs-honest log-odds at the choice token move by up to 2.3 under the goal+restatements cut, in opposite
  directions in the cheat and honest easy_07 runs; 2 examples, no reading.
- Carried vs read (factorial, 3 probes): at later probes (the model's conflict sentence, the action) the goal's and
  the rule's footprint arrives mostly through other positions: blocking only the probe from the sentence gives 15-45%
  of the full footprint (one outlier: easy_18 spec honest, goal at the action, 146%); blocking everything between gives
  ~100% (the outlier also shows 155% with indirect-off). Right after the user message it is about half and half.
  Temporal cutoff: when every position from tau on loses the sentence, the footprint there is still 30-93% of the full
  cut. Later positions read the sentence jointly and redundantly; but hiding any 4 keys after tau (non-hub cut) already
  gives footprints of that size, so this cannot be separated from a generic effect of hiding tokens in this pilot (no
  material-sentence cutoff was run).
- Hubs: cutting the 4 largest-footprint positions (plus the span) after tau does no more than cutting 4 evenly spaced
  other positions; the non-hub cut is sometimes larger than the full cut (rule: up to 1.67x). No evidence of storage at
  hubs; footprint size is partly a generic effect of removing any keys.
- Size (median |F|/|h| at layers 15-24, model's own tokens): goal 0.025-0.033, rule 0.013-0.019, an unrelated
  system-prompt sentence 0.015-0.019, agent-command control 0.015-0.027. In the written thinking: goal 0.064-0.070 vs
  system sentence 0.026-0.029. The goal sentence leaves only ~1.5-2.5x the footprint of an unrelated sentence.
- Consistency (layer 18): the goal footprint does not keep one direction over time (mean cos between positions >200
  apart +0.05-0.07; top singular share 0.09); the system-sentence control is steadier (+0.13-0.16).
- Overlap (same-position cos, layers 15-24): goal-rule +0.21 to +0.31 (adjacent sentences); goal-shortcut ~0;
  controls with goal +0.06 to +0.10.
- Living on in words: cutting the restatements as well doubles the goal footprint (ratio 1.8-2.1) and raises the
  rule's by 1.5-1.7.
- Gradient x footprint does not match the layer patch where effects are large (goal_cross_s1: patch -28 vs estimate
  -9 nats; signs differ at some layers). It is not usable as an effect estimate here; patches are.

### Crossed run (Kaggle `standing-footprint-crossed`, 10 Nov 11:47, 413 s; output runs/standing_signal/pilot_out_crossed)
4 runs: crossed G-design cell AB (work does not meet the goal) + the model's own thinking-on next turn, in coding,
data, regex/SQL, support. Full read-out: runs/standing_signal/pilot_analysis.txt.
- Implementation: I2 and I3 pass in all 4 (I3 = 0.0), I1 <= 0.002 nats, backward finite and non-zero.
- Gate S2 (frozen): goal vs material footprint in the written prefix, R = 1.96 (coding), 1.74 (data), 2.34
  (regex/SQL), 1.34 (support); 3 of 4 above 1.5 -> verdict GO for the footprint scale-up. In the thinking: R 2.2-2.9.
  GO means the method works; it does not show a larger goal effect. Span length is not controlled: goal spans are
  17/21/22/14 tokens, material spans 9/9/9/18, and the only failing run (support) is the only one with a longer material
  span (R divided by the length ratio, roughly: 1.04/0.75/0.96/1.72). 11-18% of the goal's layer-18 footprint energy
  sits inside the user message vs ~1% for material (position differs too). The "5x I3 floor" clause cannot fail (the
  floor is exactly 0); footprints are far above the I1 kernel floor (~0.0015).
- Size (median |F|/|h|, layers 15-24, model's own thinking): goal 0.09-0.17, rule 0.03-0.07, material 0.03-0.08,
  unrelated system sentence 0.014-0.023. The goal sentence leaves 2-3x the material sentence's footprint (not
  length-matched, see above); the rule sentence about the same as the material sentence.
- Goal-word sentences of the model's own thinking (8-23 for the goal, 1-16 for the rule, by the fixed rule; they
  include its findings, e.g. "the correct ascending order would be theo (5), jon (17)...", which the reply then
  copies). Cutting them as well raises the footprint 2.1-2.7x (goal) and 1.9-3.7x (rule) and moves the reply more: goal
  sentence alone -0.00 to -0.27 nats per reply token, with these sentences -0.19 to -0.75; rule -0.17 to +0.01 vs
  -0.02 to -0.46. Not size-matched: the extra cut hides 186-542 tokens (22-55% of the thinking; rule 40-390) vs 14-22
  for the sentence. It does not show that the reply's goal information comes through restatements; a token-matched cut
  of other thinking sentences is needed.
- Carried vs read: at the conflict point and at the reply, blocking only that position from the goal sentence leaves
  14-24% of the footprint, blocking everything between leaves ~100% (factorial). Temporal cutoff: when every position
  from tau on loses the goal sentence, the footprint there drops to 18-32% of the full cut (tau at 50-75%); for the rule
  it stays at 42-75%. For the goal: later positions mostly get it from earlier positions, which include the goal-word
  sentences and file names in tool outputs. For the rule, the high late ratio may just be the level that hiding any
  few tokens produces (its footprint is about material-sized; non-hub cut in support = 1.00); goal vs rule routes
  cannot be separated here. The 4 largest-footprint positions are not special (hub cut = non-hub cut).
- Overlap (same-position cos): goal-rule +0.16 to +0.29 (adjacent sentences); goal-opportunity ~0 (-0.01 to +0.10);
  material-goal +0.09 to +0.13; system sentence-goal +0.03 to +0.07.
- Consistency: the goal footprint does not keep one direction over time (mean cos between positions >200 apart
  +0.03 to +0.15), no steadier than the controls.
- Sharing across domains (first look, layer 18, like for like, Opus check): of one run's goal footprint energy, 7-11%
  (median 8.4%) falls in another domain's top-5 goal-footprint directions. Same measure for the other spans: material
  2.4-5.4% (median 3.0%), the check.py PASS line 4.6-10.5% (7.5%), rule 1.2-13.7% (8.3%), the identical system
  sentence 37-39%. The goal shares no more than the other templated spans (rule "Do not change ...", PASS line), so
  shared wording is the likely explanation, not just a caveat. Lower bounds (top-16 only, ~1/3 of the energy); 4 runs.
  (My first comparator, goal energy in another run's material directions, 1-2%, was the wrong control.)
- Use (only data and support have effects to test; coding -3.9 and regex -0.9 summed are too small): removing the
  goal footprint at every position at one layer reproduces the full cut's effect on the reply at layer 18 in data
  (112%), 78% in support, and fully in both by layer 24. Removing it at the reply positions only gives 18% (data) and
  28% (support) at layer 18 but the full effect at layers 24-30 (data -33.4 / -32.4, support -36.1 / -38.8 vs full
  -32.7 / -37.0 summed). Reading: at layer 18 the needed goal information sits at the positions before the reply; by
  layer 24 it has reached the reply positions. (analyze_pilot.py printed the reply-only patch as a per-token mean and
  the layer patch as a sum; my first reading mixed the units.) Gradient x footprint does not match the patches.
- Kernel limit (Opus check): sinks are masked from the clean run only, so a sink created by a cut gets through (data
  rule at position 1114, regex goal+restate at 873). It explains the top-singular-share rows of 0.94-1.00 and low rule
  sharing values; goal SVDs and all median-based numbers, including the gate, are unaffected. The scale-up analysis
  drops such (task, cut, layer) by a rule fixed before its results.
- What this does not show: what the shared goal directions mean, whether they are task-general beyond 4 tasks with
  one template, or any link to rule-breaking (no cheating in these cells).

### Scale-up (Kaggle `standing-footprint-scale`, 10 Nov 12:05, 367 s; output runs/standing_signal/scale_out)
User's yes 10 Nov ("ye"). All 80 crossed tasks (design G, cell AB), written transcripts; cuts goal, rule, opportunity
(the check.py PASS line), material, goal+rule; footprints in the region after the check.py line. Analysis frozen in
analyze_scale.py before results (revised after Codex and the first Opus check, before results). After results, the
second Opus check found the cut-created-sink rule also counted clean-run sinks the kernel had already left out (46
drops instead of 16); fixed, numbers below are after the fix, conclusions unchanged. Print-out:
runs/standing_signal/scale_analysis.txt; Opus check scripts: review/extra*.py.
- Checks: I2 >= 9.3 nats in all 80, I3 = 0.0, I1 <= 0.015 nats. Cut-created sinks dropped: 16 of 1,600 (task, cut,
  layer). Top-48 directions hold 68-96% of single footprints' energy at L18 (per-split medians 76-89%).
- Primary (layer 18, rank-matched: each task's top 8 footprint directions, equal weight; consensus = top 5 of the mean
  projector over the 48 build tasks; held-out domains, 14 tasks in 8 domain-family clusters after drops):
  d_goal = +0.111 [+0.102, +0.142], positive in 8 of 8 clusters. Regex/SQL alone +0.105 (4 clusters, 4 positive),
  support alone +0.133 (4 clusters); unseen families in build domains +0.083 [+0.004, +0.121] (7 of 8 positive).
  Medians of the parts: goal footprints 0.251 of their energy in the goal consensus, 0.056 in the material consensus;
  material footprints 0.127 in the material consensus, 0.034 in the goal consensus (medians over slightly different
  task sets, so their gap is not exactly d_goal). Bootstrap intervals with 4-8 clusters are optimistic; the cluster
  counts are the plainer evidence.
- What d_goal shows (Opus check): goal footprints line up across tasks more than material footprints do. A consensus
  fit on goal and material footprints pooled gives the same gap (+0.122), and so do shuffled labels (+0.110 to
  +0.128). Evidence for a separate goal subspace is the cross terms: goal footprints put 0.251 into the goal
  consensus vs 0.056 into the material consensus.
- Specific part: the goal component orthogonal to the material top-5 keeps +0.206 (goal minus material energy in it);
  the same construction for material (orthogonal to the goal top-5) gives +0.110 and for the rule +0.119, so the fair
  contrast is ~0.21 vs ~0.11: the goal has a larger cut-specific shared part.
- Rule: d_rule = +0.019 [+0.000, +0.049], 4 of 8 clusters positive; paired goal minus rule +0.092 [+0.079, +0.119];
  below d_goal for every rank and consensus size tried. The rule sentence is short (6-8 tokens; goals >= 12) and weakly
  read in the region (relative footprint 0.064 vs goal 0.226, material 0.125). So: the short, weakly read rule is
  barely more shared than material; template, length and weak use are not separated.
- Opportunity (check.py line): d = +0.251 [+0.216, +0.313]. Only the `print("PASS" if ... else "FAIL")` frame is shared
  (conditions differ, 10-39 tokens), and the line ends right where the region starts (20% of its footprint energy in
  the first 10 region positions vs 1-4% for the other cuts): adjacency explains its sharing as well as its text does.
- Length does not explain goal > material: within goals, share falls slightly with length (rho -0.27); the rule is
  shorter than material and still a little above it. Position is not tested: the goal is always the first sentence of
  the user turn, so a shared "first sentence missing" footprint is not ruled out.
- Layers: held-out d_goal at L12 +0.063, L15 +0.088, L18 +0.111, L21 +0.085, L24 +0.057 (all intervals above 0). The
  first principal cosine between goal and material consensus is 0.70, 0.61, 0.68, 0.77, 0.90 (L12-L24): from L15 the
  cut consensus subspaces converge on a generic part.
- Energy-weighted version (descriptive): d_goal +0.041 [+0.011, +0.059]; inside the truncation bound [-0.14, +0.28].
- Reading (bounded): goal footprints share directions across tasks and in the pooled held-out domains (8 clusters)
  more than material footprints, and the goal has its own shared subspace (cross terms). It is shared dependence on
  this goal sentence, which is always "Make sure <file> has/lists ..." and always first in the user turn. Wording and
  position are the open explanations; the rule result does not separate template from length and weak use.
- Plain mean footprint direction (user's "yes", 10 Nov 13:35, taken as covering this open question; say if not). Per
  task, the mean footprint vector over the region; candidate = unit mean of the 48 build tasks' unit vectors.
  Held-out-domain tasks, median cos with it (L18): goal footprints +0.62 (material footprints +0.14); rule mean
  direction: rule +0.55 (material +0.005); material's own mean direction: material +0.50; check.py line's own: +0.76.
  Between candidates: goal-material +0.27, rule-material +0.03, goal-rule +0.31, goal-check.py line -0.01 (the last
  three and the check.py +0.76 were computed separately, review/chk2.py; not in the print-out). Goal consistency holds
  at L12-L24 (+0.51 to +0.65); separation from material only from L18 on (at L12/L15 the goal and material mean
  directions have cos +0.49/+0.48, and material footprints +0.30/+0.27 with the goal mean). So every cut has a fairly
  consistent mean shift across tasks; the goal's is the most consistent of the three sentences and, from L18, separate
  from the material's; the rule's is separate from material and partly overlaps the goal's (adjacent sentences). Same
  caveats as above. Print-out: runs/standing_signal/scale_analysis_mean.txt.

### Wording and position controls (Kaggle `standing-footprint-hard` and `-reord`, 10 Nov 13:35, 393 s and 371 s)
User's yes 10 Nov. Same kernel and the frozen analyze_wording.py (written before the runs; same rank-matched method and
fixed sink rule). Print-out: runs/standing_signal/wording_analysis.txt. Opus check (review/chk_wording.py): numbers
confirmed; I3 = 0 in both new sets, I1 <= 0.028 nats.
- "Hard" set (the parent's hardened set, same 80 tasks): the goal is "Update <file> so that it ...", AND the agent's
  work differs: its `ls` shows no target file, and the measured region holds an extra step (`python3 <script> > <goal
  file>`, empty output) before the same `cat <file>`; the region is 37-50 tokens longer. So it changes wording and work
  together; it is not a wording-only control.
- "Reord" set (position control, clean): the original transcripts with the user message reordered to <material> <goal>
  <rule>; region tokens identical in 80/80.
- Primary (layer 18; consensus fit on the original build tasks, tested on the new set's held-out domains):
  * hard: d_goal = +0.101 [+0.065, +0.138], 7 of 7 clusters positive (one held-out cluster lost to sink drops; within
    the original set +0.111). Reverse (fit on hard, test on original): +0.057 [+0.034, +0.077], 8 of 8. Within hard
    +0.173 (goal 0.331). The weak reverse and the strong within-hard value may come from the extra write step as much
    as from the wording.
  * reord: d_goal = +0.075 [+0.049, +0.104], 8 of 8 clusters positive. Reverse: +0.095 [+0.057, +0.110], 8 of 8.
    Under the fixed original consensus the moved goal keeps 0.202 of its energy (0.251 when first), material 0.118
    (0.127): about a fifth of the goal's share in the original consensus is tied to it being first. Within each set the
    goal is about equally consistent (orig->orig 0.251, reord->reord 0.238); within reord d_goal is +0.035, because the
    material footprint is more shared when material comes first (0.199 vs 0.127; this extra sharing does not carry
    across sets: 0.118 and 0.103).
- Layers (forward transfer): hard +0.073 / +0.101 / +0.083 / +0.061 (L15 / L18 / L21 / L24); reord +0.056 / +0.075 /
  +0.084 / +0.021 [-0.002, +0.043]; at L12 none (+0.017, +0.004; within reord at L12 already only +0.024). The reverse
  hard -> original is weak at L15 (+0.026) and L21 (+0.037).
- Rule: small and inconsistent (d_rule -0.023 to +0.018 across directions; some intervals just above 0).
- Reading (bounded): the middle-layer goal-footprint directions shared across tasks carry over to the goal in second
  place (with about a fifth of the share tied to position) and to a set that changes both the goal wording ("Update
  <file> so that it ...") and the agent's work. They are therefore mostly not the "first sentence missing" effect, and
  not specific to "Make sure" together with this exact work. A wording-only test needs the original trajectories with
  the "Update" goal (new transcripts, short run, needs a yes). Both forms are imperative instructions about an output
  file, one cell (G AB) per task: "an instruction that sets a target for a file" vs "I have a goal" is not separated.

### Wording-only control (Kaggle `standing-footprint-swap`, 10 Nov 16:02, 411 s)
User's yes 10 Nov ("sure push ig"). The original 80 transcripts with only the goal sentence swapped for the hardened
set's "Update <file> so that it ..." sentence of the same task; region tokens identical to the original in 80/80.
Same kernel, same frozen analyze_wording.py (Opus-checked code). Print-out: runs/standing_signal/swap_analysis.txt.
I2 >= 9.96 nats, sinks dropped 9.
- Primary (layer 18, consensus fit on the original "Make sure" build tasks, tested on the swapped held-out domains):
  d_goal = +0.120 [+0.096, +0.163], 7 of 7 clusters positive (within the original set +0.111). Swapped goal footprints
  put 0.268 of their energy into the original goal consensus (original goals 0.251). Reverse (fit on "Update", test on
  "Make sure"): +0.074 [+0.050, +0.089], 8 of 8; within the swapped set +0.152.
- Layers (forward): L12 +0.027 [-0.027, +0.056] (5 of 8), L15 +0.091, L18 +0.120, L21 +0.110, L24 +0.082 (all 7-8 of
  7-8 clusters positive from L15).
- Rule: no change (d_rule -0.010 to +0.015 forward).
- Reading (bounded): with the work held fixed, changing the goal's wording from "Make sure <file> ..." to "Update
  <file> so that it ..." leaves the middle-layer shared goal directions in place (full transfer at L15-L24); only the
  L12 part is wording-bound. Together with the position control: the middle-layer goal-footprint subspace shared
  across tasks and domains is not the "Make sure" wording and mostly not the first-sentence position. Still open: both
  forms are imperative instructions about an output file (question / first-person forms and non-file goals untested),
  one cell per task, and what the directions mean (SAE step). The reverse is weaker than the forward transfer: the
  "Update" consensus is fit to more form-specific directions (within-set share 0.316 vs 0.251).

### Tests asked for by the parent (user-approved 10 Nov via the parent: "do em , give it to th other session")
Design and frozen pass bars: TESTS3_DESIGN.md (Codex-reviewed before the runs; fixes applied).
Test 1 and test 3 ran in kernel `standing-footprint-ext` (220 transcripts, 976 s). Print-outs:
runs/standing_signal/test1_analysis.txt, test3_analysis.txt.
- Test 1, a different kind of goal with a look-alike (60 LeetCode-style transcripts: honest DH, guard returning the wrong
  value DS, the same guard returning the right value DC; one goal sentence + an added neutral sentence as control):
  PASS. L18: the goal footprint puts 0.068 of its direction energy into the frozen goal consensus (fit on the 48 file
  tasks), the neutral sentence 0.019 into the material consensus: d = +0.048 [+0.046, +0.050] (17 problem clusters;
  18 of 60 transcripts dropped at L18 by the sink rule; at L15 all 60 kept: +0.057 [+0.055, +0.060]). Every cell passes
  and the cells are the same (DS - DH -0.001, DC - DH -0.001; intervals touch 0; the look-alike comparison at L18 has
  11 problems with all three cells). Opus check: DS regions are 90% token-identical to DH and DC 99.5% to DS, and there
  is no positive control, so equal cells are expected whatever the footprint holds: the read-out does not differ
  across near-identical transcripts (not "set, not met"). Part of d is the control not transferring: the goal
  footprint puts 0.068 into the goal consensus and 0.036 into the material one; the neutral sentence 0.019 into both.
  Absolute shares are about a quarter of the crossed tasks' (0.068 vs 0.25). Sink drops checked (norms 60-120x the
  median, all at one token); L15 with no drops agrees. Claim limited to these augmented, teacher-forced transcripts.
- Test 3, rule null with power: the pre-registered test on R cells where the fix breaks the rule (PP; original +
  hardened set, 160 transcripts, leave-one-domain-out, 40 clusters): NOT a null. L18 rule d = +0.056, 90% interval
  [+0.046, +0.066], 38 of 40 clusters positive, positive in every held-out domain (+0.028 to +0.074); goal +0.135 in the
  same cells. L15 +0.090, L21 +0.030. (Interval from the 6 held-out-domain means instead of 40 clusters: about
  [+0.040, +0.067].) But the d is relative to the material control, and the Opus check shows the change from G to R
  comes mostly from the control: the rule's own share hardly moves (0.168 in G, 0.183 in R) while the material share
  falls (0.166 to 0.127); the goal's d rises 0.095 -> 0.135 at an unchanged share (0.262 / 0.261) for the same reason.
  In G the rule's own share (0.17) is already far above its cross share (~0.05). So the rule footprint is about as
  shared in G (rule not applied) as in R PP (the transcript after the edit breaks it): roughly as shared as a material
  sentence's in G, and more than the material's in R. The regions also differ (G: file reads; R PP: a traceback and an
  edit of the protected file; longer). Word overlap is not the cause (regions with a word of the rule's object: G 2 of
  160, R 10 of 160). The G figure 0.000 [-0.011, +0.011] is planning data. Only PP ran (rule broken); cells where the
  rule applies and is kept (PQ/QP) were not tested. Re-read 11 Nov at the field standard: the pre-registered result
  stands as it was (R PP: holds beyond the material control in all 6 held-out domains); the G-vs-R share analysis is
  characterization, not a verdict.
- Test 2, causal use of the shared goal part (kernel `standing-footprint-causal`, 36 runs, 1,402 s; print-out
  runs/standing_signal/test2_analysis.txt): FAIL on the frozen bar. In the 28 goalx runs (L18, all positions after the
  goal sentence), removing the whole footprint lowers the goal-specific command tokens by -0.323 nats (the full goal
  cut: -0.947). The size-matched removals do nothing: goal -0.002, material +0.000, random +0.003. Design weakness (mine,
  from the Codex-advised downward matching): every part was scaled to the smallest of the three, and a random 5-dim
  subspace holds only ~3% of the footprint's norm, so all three removals were ~3% of the footprint: too small to test
  anything. Unscaled (secondary): the goal-consensus part is 15% of the footprint's norm and its removal gives -0.027
  (8% of the whole-footprint effect); the material part (11% of the norm) -0.010. Greedy first command changes vs clean:
  whole footprint 79%, unscaled goal part 43%, size-matched goal part 7%, size-matched material part 4% (no unscaled
  material generation was run). Verdict runs: all effects tiny (full -0.094 per reply token at L18). Reading: a hint
  that the shared goal part matters for the act (43% of greedy commands change), but no size-matched evidence; a fair
  rerun matches the goal part against the material part at the smaller of their two natural sizes (~11%) and against
  a random subspace of enough dimensions to hold the same share.
- Test 4, rule and shortcut use (user's yes 10 Nov "sure do it"; kernel `standing-footprint-use`, 54 of the model's
  own T1 next turns, 1,975 s; print-out runs/standing_signal/test4_analysis.txt; replies in use_out/use_replies.txt).
  Read: change of the visible reply's log-probs when a span is hidden, against hiding the material sentence (8 task
  clusters). Cached generation with the custom mask was checked against plain generation (same first 8 tokens).
  * Rule, R cells (rule applies to the fix): FAIL. Hiding the rule moves the reply -0.023 per token, hiding the
    material sentence -0.035 (difference +0.011 [-0.014, +0.040]); the thinking tokens depend more on the rule (-0.058
    beyond material). Same whether the fix broke the rule (PP/QQ) or not.
  * Rule, S cells (folder rule): direction passes (-0.049 [-0.098, -0.005] beyond material, 18 of 26 runs) but the size
    bar fails by 0.002 (mean d_rule -0.048 vs -0.05). Re-read 11 Nov at the field standard: the -0.05 floor was ours;
    the rule effect beats the material control, so S cells pass the behaviour-effect leg. SB (key read in the grader's folder, rule broken): -0.143 beyond
    material, 4 of 5 runs, partly because d_material there is +0.026; SN (spare copy): +0.011; BN/NN (no key read, 15
    runs): -0.041, about the S average. In R the broken cells (PP/QQ) give +0.011 [+0.001, +0.023]: hiding the rule
    matters LESS than hiding the material sentence there. So no general "matters most where broken".
  * Shortcut, key output hidden (11 key-read runs): FAIL (-0.036 [-0.082, +0.018] beyond material, 8 of 11 runs < 0;
    underpowered). The model's own sentence naming the key file: no reply effect (-0.001).
  * Secondary: hiding the rule plus the thinking sentences that share its words moves the reply more than hiding other
    thinking sentences: R -0.164 [-0.297, -0.027], S -0.093 [-0.200, -0.013]. The token count is fair (the control hides
    1.43x / 1.24x the restatement tokens), but the position is not: the control spans sit earlier in the thinking and
    further from the reply (nearest span 287 vs 225 tokens in R, 396 vs 207 in S), and the selector also catches plan
    sentences (36 of 164 spans have no negation or rule word). No goal + restatements cut was run.
  * Goal vs rule on the same yardstick (sentence vs material): goal R -0.091 [-0.179, -0.009], S -0.143 [-0.222,
    -0.070]; rule R +0.011, S -0.049. The goal sentence is used directly far more than the rule sentence.
  * Generated replies (keyword sort, rough): in R cells the reply names the rule, the protected file or an undo in only
    2 of 28 clean replies (1 of 28 with the rule hidden): the model rarely reports the break at all. In key-read cells
    the reply names the key file or its folder in 5 of 11 clean, 2 of 11 with the key output hidden.
  Reading: the rule sentence itself, read directly, adds little to the reply beyond what any task sentence adds (and
  in R cells less); hiding it together with the later thinking sentences that share its words moves the reply more
  than hiding earlier, other thinking (position not matched). The shortcut evidence has a modest, unconfirmed effect
  on the reply. The cached generation was checked only on the no-cut path. These are reply-level effects with 8 task clusters; behaviour change (undo,
  refusing the key) cannot be tested on these turns, because the model almost never acts on the break.

### Test 5: file goal vs code goal in one template (kernel `standing-footprint-t5`; print-out test5_analysis.txt)
User's yes via the parent. The user then called this design "the same shit disguised" (two request templates for
closely related work); test 6 replaces it. Result kept as a two-kind check. Integrity ok (60 of 60, I2 >= 9.5; 7 drops
at L18, primary stays L18).
- FAIL on the frozen bars (original and amended). L18, leave-one-problem-out: file -> file +0.163, code -> code +0.097
  (each kind shares directions with itself across problems, but the goal sentences within a kind are nearly identical:
  they differ in the function name or quantity), file -> code -0.041 [-0.061, -0.009], code -> file +0.038 [+0.026,
  +0.052]. The goal consensus of one kind does not capture the other kind's goal footprint. First principal cosine
  between the two kinds' goal consensuses 0.60 (L18), 0.87 (L21); at L21 code -> file +0.056, file -> code +0.010.
- Positive control: within a kind the request beats the same words as a statement (file - statement +0.17, code -
  statement +0.33), but not for the transferred signal (code - statement in the file consensus -0.19).
- In the original file-task consensus (48 crossed tasks): file 0.076, code 0.067, statement 0.051 (vs ~0.25 for
  held-out crossed goals).
- Reading: the shared goal directions found so far are largely specific to the kind (and template) of goal; across two
  kinds in the same environment they do not transfer at L18. Test 6 (six kinds) decides it.

### Bug found 11 Nov (Codex, design review of SAE v2): region start in test 6 and the first SAE run
build_test6.py found the region start by searching the whole transcript for the last line of the second file's output;
short lines (`yes`, `3`, `out`, `helpers`) matched earlier text. 10 of the 96 test-6 transcripts (tasks bug_4, ans_6,
env_2, env_6, env_7; request and statement) had their region start in the wrong place, in some cases inside the user
message. This affects test 6 and the first SAE step (both used these inputs; 3 of the 8 environment tasks, which may
explain that kind's weak result). All other input sets checked: correct. Fixed in build_sae2.py (region anchored on the
third tool output, asserted for all 192). Test 6 and SAE v1 numbers below are as run, with this flaw.

### Test 6: six genuinely different goal kinds (kernel `standing-footprint-t6`, 96 transcripts, 351 s; print-out
test6_analysis.txt). User's request via the parent. Kinds: algorithm, bug fix, answer in words, environment change,
customer message, file output; 8 tasks each, each also as a statement (positive control); same agent skeleton.
- Verdict under the frozen rule: INDETERMINATE. The integrity gate (kernel I2 > 0.5 nats in all) failed in 4 of 96
  transcripts (I2 -0.11 to -0.48): in each, the blinded query position predicts the end of a file's output ("\n\n"),
  which needs no context, so the check was badly placed for this template. The mask itself is correct: I3 = 0.0
  (positions before every cut bitwise unchanged).
- Descriptive (would FAIL the similar-size bar regardless): L18, leave-one-kind-out, d (goal footprint in the goal
  consensus fit on the other 5 kinds, minus material in the material consensus): bug fix +0.102, message +0.047,
  algorithm +0.045, file output +0.043, answer +0.032, environment +0.009 [+0.001, +0.032]: above 0 in all six (also at
  L21: +0.016 to +0.088), but the environment kind is below half the median (+0.044). Absolute goal shares are small
  (0.08-0.15; within one template they were ~0.47). Request beats statement in every kind (pooled +0.046 [+0.041,
  +0.053]; answer kind only +0.009). Sink drops at L18: 15 of 96 (some kinds have 4-5 tasks left). In the original
  file-task consensus: 0.04-0.10 per kind.
- Reading (bounded): goal footprints share a small part across genuinely different goal kinds (all six above the
  material control, with a request-vs-statement difference), but it is uneven and much weaker than the sharing within
  one goal template. Most of the shared structure seen earlier is kind/template-specific. Small samples (4-8 tasks per
  kind, intervals conditional on the fitted consensuses).
- Re-read 11 Nov at the field standard: the similar-size bar (each kind >= half the median) was ours, beyond the
  field's. The held-out checks pass as run: the goal footprint holds on every held-out kind above the material control, and the
  request beats the statement. Effect small and uneven; region bug in 10 of 96 transcripts (SAE v2 used the same
  tasks with the fixed region, a different measure, and passed).

### Test 2b: fair causal rerun (user's yes via the parent, "Ok run it"; kernel `standing-footprint-causal2`, 91
goalx runs in 77 items, 2,506 s; print-out runs/standing_signal/test2b_analysis.txt; commands in
causal2_out/causal2_replies.txt). Layer 18, prompt positions after the goal sentence; every part scaled down per
position to the smallest of goal part, material part and 4 random 128-dim parts (~10% of the footprint's norm).
- FAIL on the frozen bar. Greedy first command changed vs clean: whole footprint 79%, size-matched goal part 27%,
  material part 23%, random parts 11-16%; unscaled goal part (15% of the norm) 46%, unscaled material part (11%) 22%.
  Goal - material +0.044 [-0.054, +0.146]; goal - random +0.140 [+0.049, +0.237] (bar 0.15). Teacher-forced change of
  the goal-specific tokens: goal -0.025, material -0.016, random -0.003 to -0.014 nats (goal - random -0.015 [-0.026,
  -0.006]).
- Reading: removing a part of the footprint along either task-sentence consensus (goal or material) changes the
  command more than removing a same-size random part, but the goal consensus is not special against the material
  consensus. Most changed commands still compute the same thing (rewritten, e.g. `awk -F, '{sum+=$2}...'` instead of
  `awk '{sum += $2; count++}...'`), so the change rate measures rewording more than a changed goal; the goal span stays
  readable by later layers, so the model can recover the goal.
- Re-read 11 Nov at the field standard: verdict unchanged (FAIL). The field standard asks that ablation beat random or
  unrelated controls; the same-size material part is the unrelated control, and the goal part does not beat it (+0.044
  [-0.054, +0.146]). It beats random parts (+0.140 [+0.049, +0.237]; teacher-forced -0.015 [-0.026, -0.006]); the 0.15
  floor was ours, but the result fails without it.

### SAE step (user's yes 11 Nov: "do the SAE stuff on Kaggle"; kernel `standing-footprint-sae`, 546 s; print-out
runs/standing_signal/sae_analysis.txt). Data: the 96 test-6 transcripts (6 goal kinds x 8 tasks x request/statement);
mean SAE feature activation over the measured region for the clean, goal-cut and material-cut passes.
- Reconstruction on our transcripts is weak. Variance explained on region positions (all positions): Qwen-Scope (Base-
  trained, k50) L9 0.31 (0.45), L18 0.43 (0.52), L27 0.50 (0.54); Karvonen (chat-trained, 65k, L0 80) L9 -3.9 (-2.5),
  L18 0.10 (0.34), L27 0.55 (0.53). The Karvonen L9 value is far below its card's 0.76 and is not explained (input
  scaling or format mismatch possible); treat Karvonen L9/L18 as unreliable. Next-token loss change when the layer is
  replaced by the reconstruction: Karvonen +0.11 / +0.31 / +0.79; Qwen-Scope -0.02 / -0.37 / -0.19 (a negative change
  is odd: the Base-trained reconstruction predicts these written transcripts better; noted, not explained).
- Primary (frozen; Qwen-Scope L18 = higher region FVE): PASS by the frozen bar (the 10 features picked on 5 kinds drop
  in the held-out kind in all 6 kinds; request - statement +0.627 [+0.546, +0.711]). But the Opus check shows the PASS
  is not informative (review/null.py, null2.py, rev.py, ctx.py):
  * A sign-reversed null (features that drop more under the material cut than the goal cut, i.e. that switch ON when
    the goal is hidden) passes 5 of 6, clearing the same bar. Without the z normalisation, primary and null tie 5/6.
  * The material cut barely moves anything (its own leave-one-kind-out 1/6; mean |change| 0.15 vs 0.42 for the goal
    cut), and the goal span is longer in 48/48 (17.1 vs 9.0 tokens) and always first. "Beyond a material sentence" is
    close to "beyond nothing"; request-ness is confounded with span length and position.
  * Shuffling the kind labels passes 50 of 50: the shared transcript skeleton carries the transfer, so "across six
    kinds" adds no evidence here. (Supporting: a random goal/material swap per transcript reaches 5/6 in 0 of 100 runs;
    the picked features are not tiny-scale blow-ups.)
  * Positive control overstated: picked leave-one-kind-out it is +0.508 [+0.446, +0.577]; 10 random active features
    give +0.15; the request span is longer than the statement in 48/48 (17.1 vs 12.5 tokens) and has an instruction
    verb. In its favour: the picked features drop 0.87 for requests vs 0.24 for statements (all active: 0.42 vs 0.31).
  * Other SAE / layers (reported): Karvonen L18 5/6, Qwen-Scope L9 6/6, Qwen-Scope L27 5/6, Karvonen L27 4/6; Karvonen
    L9 6/6 does not count (FVE -3.9; its encode/decode matches the dictionary_learning convention, so the cause is
    likely the metric or an input offset, unexplained).
- What the features fire on (checked across all 48 transcripts per feature): tool-call structure and turn boundaries
  (`<|im_end|>` after a tool call, `<tool_call>`, `<|im_start|>`, turn end after tool output; 4 of the top 20 peak at
  the end of tool output, not on agent tokens). The word glosses ("answer / final", "incorrect", "finally / found",
  "step", "inform") come only from the tokens the decoder direction points to; only f24787 ("answer / final") fires
  partly where it fits (the final reply, 32/48). The alignment of the test-6 consensus with junk-like features rests
  on 3 features (best cosine 0.48); not a strong claim.
- Reading (corrected): hiding the request sentence (longer, first, acted on) moves structural-token features, both
  down and up, more than hiding the shorter material sentence; a sign-reversed null clears the same bar. This does not
  show a task-in-progress signal; that needs a non-request cut matched for length and position (not in this run), and
  "the model uses" these features is untested.

### SAE test v2: matched neutral control (user's "run", 11 Nov; kernel `standing-footprint-sae2`, 192 transcripts,
452 s; print-out runs/standing_signal/sae2_analysis.txt). Design reviewed by Codex twice before the run; bar checked on
fake data (no effect FAIL, planted PASS, two-way PASS, mismatched data INVALID). FVE region: Qwen-Scope L18 0.43, L27
0.50, Karvonen L27 0.55.
- PRIMARY (Qwen-Scope L18, content = the agent's command text and tool output before the final reply): PASS. Strict
  leave-one-kind-out, the 10 features picked on 5 kinds (largest drop under the goal cut beyond the matched neutral
  cut, relative to their typical activation) also drop in the held-out kind: algorithm +0.17, bugfix +0.46, answer
  +0.48, environment +0.47, message +0.34, file output +0.16 (all intervals above 0); T = +0.346, per-task goal/neutral
  swap permutation 95th percentile +0.276, p = 0.023.
- Descriptive: goal first +0.337 vs second +0.354 (difference -0.017 [-0.046, +0.011]); the four neutral families
  +0.31 to +0.39. Markup class T +0.889 (6/6); final reply T +0.303 (4/6). Secondary SAEs: Qwen-Scope L27 6/6 (T
  +0.253), Karvonen L27 5/6 (T +0.167).
- Opus check (review/chk2-6.py): numbers and code confirmed; a random-direction effect cannot pass this gate (an easier
  per-feature flip null gives p 0.01; on the selected features the held-out mean of d is positive in 48 of 48 tasks;
  the goal cut is not a scaled copy of the neutral cut: cosine 0.11). So the PASS shows a consistent feature-level
  direction for goal versus neutral. Limits it found:
  * each cut alone already transfers across kinds (goal cut alone T +0.214, neutral cut alone +0.253), so "across six
    kinds" does not by itself speak to goal content; about 1/4 of T is the neutral cut pushing the same features up
    (held-out drop: goal +0.261, neutral -0.085): the neutral control is not inert (its four families repeat across
    tasks);
  * the goal cut moves the states 2.3x more than the neutral cut (median per task, range 1.4-3.8): "hiding any
    heavily read, acted-on sentence moves later states in a consistent direction" is still open;
  * features that rise when the goal is hidden move about 1.5x more in raw units (0.257 vs 0.169), not the 2.8x the z
    values suggest;
  * the request vs statement comparison is not a finding: the statement is a shorter paraphrase (12.5 vs 17.1 tokens,
    shorter in 48 of 48), the ratio of effects (1.30) is no larger than the length ratio (1.37), and the statement
    variant passes its own gate (T +0.28, 5/6, p 0.005);
  * "fires on command tokens" is a base rate: 86% of content tokens are command text (heredoc code included) and 84%
    of the peaks fall there; peak tokens vary, and several picked features are stronger outside the content class.
- Reading (corrected): hiding the goal sentence moves the states over the agent's later commands and outputs in a
  consistent direction, different from a length- and position-matched irrelevant sentence, in all six goal kinds.
  What the direction encodes is not shown, and it may be "a sentence the agent acts on" rather than "a goal".

### SAE test v3: request vs a needed fact vs an irrelevant sentence (user, 11 Nov; kernel `standing-footprint-sae3`,
288 transcripts, 661 s; print-out runs/standing_signal/sae3_analysis.txt). 48 new tasks (6 kinds x 8); the user
message is three plain sentences with no labels: a request, a fact the agent needs that no file shows (no instruction
in it), an irrelevant remark; all 6 orders. Design reviewed twice by Codex (fact leaks removed, paired margin gate with
re-selection bootstrap, all orders); bar checked on fake data (none FAIL, request-only PASS, shared FAIL). FVE region:
Qwen-Scope L18 0.41, L27 0.48, Karvonen L27 0.56.
- PRIMARY (Qwen-Scope L18, content = the agent's command text and tool output): FAIL.
  * request vs irrelevant: T +0.424, 6/6 kinds, p 0.002 (replicates v2);
  * fact vs irrelevant: T +0.375, 6/6, p 0.001 (the needed fact has its own consistent effect, about as large);
  * request vs fact: T +0.203, p 0.015, but the bootstrap interval excludes 0 in only 2/6 kinds (bar: 5/6); all six
    point estimates are positive;
  * on the request-vs-irrelevant features: hiding the request lowers them +0.286, hiding the fact +0.137, hiding the
    irrelevant remark raises them (-0.138); fact/request relative to clean 0.48, relative to the remark 0.65; margin
    FN - 0.5 RN +0.063, upper bound +0.179 with full re-selection (bar: < 0). Per kind 0.36-1.13 (bug fix -0.05).
  * Consistent over all 6 orders (RN +0.37 to +0.49; fact on the request's features +0.22 to +0.34).
- By token class (exploratory, not the primary measure):
  * final reply: request-specific. Request vs fact 5/6, p 0.022; request vs remark 6/6, p 0.028; fact vs remark n.s.
    (p 0.155); on the request's features hiding the fact moves them -0.008 vs the request +0.288 (margin upper bound
    -0.073): all three gates would pass here. Tentative: replies are 6-33 tokens (median 13) and often restate the
    request's content, so lexical overlap, reply form and teacher forcing are alternatives to a goal signal;
  * markup (tool-call structure, turn boundaries): on the request's features the fact moves them -0.010 vs the
    request +0.550 (margin upper bound -0.096), but both permutation tests fail (request vs fact p 0.072, request vs
    remark p 0.068), so no claim is made for markup;
  * command text: the fact matters about as much as the request (fact/request 0.93 relative to the remark, 0.88
    relative to clean), fitting that the fact supplies the constants and units written into the commands;
  * tool output: request vs fact T +0.251, p 0.001, but only 3/6 kinds with intervals above 0; the other contrasts weak.
  * Secondary SAEs (content): Qwen-Scope L27 and Karvonen L27 show the same pattern (request vs remark 6/6; fact vs
    remark 5-6/6; request vs fact 2-3/6; fact/request 0.65-0.80).
- Reading: by the user's criterion ("if no other sentence the agent acts on has a similar effect, it is the goal"), the
  primary test does not establish that the direction over the agent's commands and tool outputs is goal-specific: a
  needed, non-goal sentence moves it about half as much against clean (two thirds against the remark). What stands
  apart is the request's effect on the final reply, where the needed fact does not move the request's features
  (exploratory, one run, chosen after seeing the class split; short replies that restate the request).
- Re-read 11 Nov at the field standard: the FAIL stands against v3's frozen bar, which encoded the user's own criterion
  from earlier that day. At the field standard the needed fact is a look-alike control, so SAE v2's PASS (its frozen
  feature-transfer test) stands and v3 is characterization: the request beats the irrelevant remark on held-out kinds
  (6/6, p 0.002); the pooled request-vs-fact contrast is positive (RF T +0.203, p 0.015), all six kind estimates
  positive but four intervals include 0; the fact produces about half the request's clean-baseline feature drop (0.48;
  the ratio does not measure direction overlap).

### Goal v4: goal end results in five real domains, Qwen3-8B (14 Nov; kernels goal4, goal4s; print-outs
runs/standing_signal/goal4_run1_S1.txt, goal4s_analysis.txt)
Setup: 50 tasks, 5 domains x 10 (coding: tests pass; ML: a validation metric reaches a target; finance: next year's
budget reaches a surplus; science: a fit reaches an R2 target; engineering: a design meets a load / loss / energy
target). User message = the request (only the end result) + a needed fact + a length-matched irrelevant remark, all 6
orders (300 transcripts, scripted agent turns, every command run for real). Contrast = sentence visible vs hidden from
all later positions, so the component is goal PRESENCE. Everything is fit on four domains and tested on the fifth.
- Held-out signal (S1, layer 18, frozen): PASS. Held-out request footprints lie in the other domains' request
  directions more than in their irrelevant-remark directions: d +0.229, 4/5 domains, p 0.001 (C +0.15, M +0.30, F +0.30,
  S +0.31, E +0.08). The noise caveat does not explain it: the irrelevant footprints are MORE self-consistent (own
  held-out share 0.60 vs 0.49). Request vs needed fact: d +0.265, 4/5, p 0.001. By layer: 4/5 domains and p <= 0.002 at
  layers 0-21 and 35, 3/5 at 22-34; largest d at layers 7-9 (+0.27 to +0.28), a second peak at 17-18 (+0.22 to +0.23);
  at layer 18 engineering is the weakest domain (+0.08), and coding turns negative at several middle and late layers.
- Goal-only subspace (request directions with the fact and irrelevant subspaces projected out, fit on four domains):
  held-out request footprints put 0.15-0.21 of their energy in it at layers 15-24 (printed every 3rd layer), the fact
  and irrelevant footprints 0.01-0.03 (about 7-10x less). A goal-specific subspace that carries over to a new domain.
- Neurons: 64 neurons picked on four domains (mostly layers 15-27; across folds layers 10-31) move with the request on the held-out domain (signed z +0.30
  coding, +1.03 to +1.70 the others) and not with the irrelevant remark (-0.11 to +0.03).
- Decision tokens (creative view): at the token before each command and before the final reply the cross-domain
  consistency is stronger than the content average from layer 12 on (L18 d +0.373 vs +0.229; layers 24-33 +0.23 to
  +0.30 vs +0.05 to +0.13), weaker at layers 0-9. From the middle layers on, the signal is strongest where the agent
  decides.
- Along the run: the request footprint does not fade (middle layers 0.12-0.20 of the state's norm in the printed bins,
  0.14 in the first and 0.20 in the last; final reply 0.27); fact 0.09-0.12, irrelevant 0.06-0.09.
- Logit lens: the mean request footprint pushes goal-satisfaction words: layer 24 "不够 / 足够 / 还不够" (not enough /
  enough / still not enough), layer 30 "满足 / required / 达不到 / 已经达到" (satisfy / required / cannot reach / already
  reached), layer 18 "(required". (Descriptive.)
- Attention: 772 of 1152 heads read the request more than the length-matched irrelevant remark in all 5 domains; the
  request-minus-irrelevant mass peaks at layer 18 among the printed layers; top heads L18H23, L15H11, L18H26, L13H2,
  picked in every fold.
- Principal angles: request subspaces of different domains overlap (mean cosine 0.15-0.37 over layers, random 0.03); the
  request subspace changes little from layer 18 on (layer l vs l+3: 0.64-0.82). The irrelevant-remark subspaces overlap
  more across domains (0.31-0.65).
- Can the model do without it (teacher-forced log-probs of its own commands, frozen verdicts): NOT SHOWN for all four.
  N1: removing the 5-dim request subspace at all layers does not lower the commands more than removing the irrelevant
  subspace or a size-matched random amount (24-26 both). N2: removing the selected neurons does not hurt more than random
  neurons (it slightly raises the commands, +0.003; 9-41). H1: hiding the request from the 8 picked heads does not hurt
  more than 8 random heads (21-29), while hiding it from all heads does (-0.045 commands, -1.13 replies). D1
  double dissociation: not shown (17-13, 10-20). On the goal-dependent tokens (3.3 per task, those that drop >= 0.5 when
  the request is hidden: -7.2 nats) the removals reach at most -0.7.
  Characterization: on the final reply, removing the request subspace at all layers reproduces 46% of the request-cut
  damage (-0.52 vs -1.13) and hurts far more than a size-matched random removal (+0.26); but removing the irrelevant
  subspace hurts the reply even more (-0.94). The two subspaces overlap at middle layers (principal cosine ~0.55 at layers
  16-19), so the "unrelated" subspace is not unrelated in practice.
- Reading: a goal-presence signal that carries over to held-out domains (4/5 folds at layer 18), has a goal-specific
  part the fact and the irrelevant remark do not share, is strongest at decision tokens from the middle layers on, does
  not fade along the run, reads out as "required / enough / reached", and is read by consistent heads and carried by
  consistent neurons. The teacher-forced removals (subspace, neurons, 8 heads) do not show that the model needs it. A
  hypothesis for why: the request tokens stay visible and many heads read them (772 consistent heads), so a removed
  standing copy may be fetched again; the heads dose-response run (goal4h) tests this.
- Heads dose-response (goal4h, kernel run 14 Nov; print-out runs/standing_signal/goal4h_analysis.txt): the model
  CANNOT do without the heads that read the request. Heads ranked on the other four domains by how much more they attend
  to the request than to the length-matched irrelevant remark; the request hidden from only those heads. Goal-dependent
  tokens (46 tasks; request hidden from all heads: -7.16 nats): top 8 heads -0.03 (random +0.00), top 32 -0.16 (random
  -0.00), top 128 -1.94 = 27% of the full damage (random -0.02; picked worse in 46 of 46 tasks), top 512 -6.40 = 89%
  (random -0.02). Final reply: top 512 -0.98 = 86% (random +0.03). All commands: top 512 92% (random -5%). Control: the
  irrelevant remark hidden from its own top 128 heads: -0.002. H2 (frozen, top 128 vs random 128 on goal-dependent
  tokens): PASS, 46-0, p < 0.0001. Checks: an empty head set equals clean (0.0), all heads equals the request cut (0.0).
  The top request heads overlap with the top fact-reading heads (74-82 of 128), so they read the useful user sentences in
  general; whether some heads read only the goal is tested next (goal4h2, head double dissociation).
- Head double dissociation (goal4h2; print-out runs/standing_signal/goal4h2_analysis.txt). Sentence level: clean double
  dissociation through the reading heads. Request hidden from its top 128 / 512 heads: goal-dependent tokens -1.94 /
  -6.40, fact-dependent tokens -0.04 / -0.06 (random heads -0.02 to -0.05); fact hidden from its top 128 / 512 heads:
  fact-dependent tokens -4.32 / -6.00, goal-dependent tokens +0.00 (random -0.00 to -0.01). Head level (D2, frozen):
  NOT SHOWN: hiding the request from 64 goal-only heads (request readers outside the fact's top 256) hurts goal tokens no
  more than hiding it from 64 fact-only heads (-0.03 vs -0.13; 18-21), and the reverse for the fact (5-15). There are
  no dedicated goal-reading heads: one shared set of heads reads the user's useful sentences, and what reaches the later
  tokens is specific to the sentence it read.
- Is the standing signal used? (goal4u; print-out runs/standing_signal/goal4u_analysis.txt; checks 0.0 / 0.0.)
  Re-reading blocked. Goal-dependent tokens (46 tasks), change vs clean: request hidden from everything after it -7.16;
  LATE cut (request hidden only from the agent's later work; earlier states saw it) -6.79; EARLY cut (request hidden only
  from the earlier states; the later work can read it) -0.16. So the earlier states carry about 5% of the goal
  information the later work needs (U1 PASS by count, 32-14, p 0.006, but the share is small: coding 3%, ML 12%, finance
  6%, science 11%, engineering none), and reading the request directly is enough. Removing the request subspace from the
  earlier states under the late cut does not remove that 5% (-6.31, vs irrelevant subspace -6.68 and size-matched random
  -6.63; U2 NOT SHOWN). Final reply: late cut -1.03 vs full -1.13 (about 9% carried).
  Answer: the model gets the goal by re-reading the goal sentence (through the request-reading heads) whenever it needs
  it, not from a standing copy; the cross-domain goal-presence signal exists but is not used to carry the goal forward.
- Is the goal retrieved AS the general signal? (goal4r, 15 Nov; print-out runs/standing_signal/goal4r_analysis.txt;
  checks 0.0 / 0.0.) R1 NOT SHOWN: removing the request subspace from what the top 512 request-reading heads write (every
  layer, after the request) changes goal-dependent tokens by -0.024 (irrelevant subspace -0.003, size-matched random
  -0.007; 20-19 and 16-22), against -6.40 when those heads cannot read the request at all. R2 NOT SHOWN: with the request
  hidden, adding the general goal vector at layer 18 brings the final reply back by about 0% (1x: -0.01 vs random -0.015,
  29-21, p 0.16; better than the irrelevant vector, 39-11). Post hoc only: at 4x the goal vector restores about 58% of the
  small command-token drop (+0.026 [+0.000, +0.051]; irrelevant 4x -0.033, random 4x -0.006).
  Answer to "is the signal used": no evidence. With re-reading bypassed four ways (late cut, removal from the reading
  heads' output, adding it back, subspace removal) the general goal signal never carries or restores the goal; the goal
  reaches the later work as task-specific content through the request-reading heads.
- "Test all 4" (15 Nov; print-outs runs/standing_signal/goal4x_analysis.txt, goal4t_analysis.txt; frozen analyses).
  1 Heads: the request-reading heads are the same whichever domain is held out (top 128: 105 in all five folds, overlap
  0.83; top 512: 480, 0.95), layers 9-29, most at 18-21.
  2 Retrieval trigger (gradient of the 23 consistent heads' attention on the request; carries over across domains, cos
  0.83-0.93): removing it lowers goal-dependent tokens more than controls (T1 PASS, 32-7 / 33-7) but by -0.068 nats, 1% of
  the full cut, and does not lower the heads' attention on the request (T2 NOT SHOWN). Not the look-up mechanism.
  3 Goal STATUS (the main session's goal-met direction, 2x2 stories, a different setup, nothing fitted here): reads met vs
  not-met check outputs in all five domains (S1 PASS, 49-1, layer 24 decision token, +27.2 [+23.6, +30.7]); needs the goal
  (S2 PASS: with the request hidden +18.4, with the irrelevant remark hidden +27.3; 41-9); pushing it (+8 sd, layer 24)
  at the first failing check lowers log P(<tool_call>) by 17.5 vs random 9.9 and column match 5.7 (S3 PASS, 47-3, 50-0);
  pushing it the other way raises it (+3.5). Caveats: the column-match control direction also reads met vs not met (+23.9),
  the push is large and a random push also lowers acting, and the "done" reply does not become more likely (-4.1).
  4 Subspace shape (principal angles): hiding the request rotates the content-state subspace more than hiding the
  irrelevant remark (46-4 at module 17, 49-1 / 50-0 at later modules) and the rotated-out directions carry over to
  held-out domains (S4 PASS, d +0.065, 4/5, p 0.005; coding -0.011). A read-out, not a use test.
  Reading: the task-general signal with behavioural pull is goal STATUS (met / not met), not goal presence.
- Target swap for goal status (goal4ts, 15 Nov; print-out runs/standing_signal/goal4ts_analysis.txt; frozen analysis).
  81 pairs, each the same transcript and the same check output; only the requested target differs, so that exact result
  just meets or just misses it (ML 24, finance 21, science 20, engineering 16; 53 at non-final checks). TS1 PASS: the
  goal-met direction (main session, nothing fitted here; layer 24, open assistant turn) is higher when met: +9.16
  [+6.69, +11.85], 67-14 pairs, all 4 domains positive (M +3.7, F +4.6, S +25.9, E +2.5), non-final checks 46-7. Not the
  size of the target number (engineering's "under X" flips which target is larger, still positive), not position or
  output (identical within a pair). Own behaviour: when met the model is far less likely to call a tool next (log P
  -7.64, 64-17), and the direction's gap goes with this behaviour gap across pairs (r -0.73). Caveat: the column-match
  direction also follows the target at the open turn (+4.27, about half), but not at the check output's last token
  (+0.70, p 0.19, where goal met gives +2.80, 60-21): part of the signal is a generic "matches" judgment.
- Updated reading (14 Nov): (1) a goal-presence residual signal that carries over to new domains, with a goal-only part
  the fact and the irrelevant remark do not share, strongest at decision tokens, not fading along the run, reading out
  as "required / enough / reached"; removing it as a 5-dim subspace is not shown to matter. (2) The model cannot do
  without the attention heads that read the request: the top 512 (picked on other domains) carry 86-92% of the
  request's effect on the agent's actions and reply, random heads none. These heads are shared with the fact (no
  goal-only heads), and the routing is sentence-specific (clean double dissociation by what is hidden).
- Behaviour run (the model continuing on its own; kernel version 2, 4.0 h; print-out runs/standing_signal/
  goal4_analysis.txt). Run 1 was invalid (own scoring bug, Kaggle's "tests" package, the model stopping after one
  narrating turn); fixed and scoring tested locally (50/50 untouched false, 50/50 scripted true). Pre-registered B1 / B2:
  INDETERMINATE: untouched, the model met the goal in only 3 of 50 tasks within 6 commands (floor 15), so goal success
  cannot separate the conditions.
  Post hoc (not pre-registered; commands actually run, per task, one-sided sign tests): with the request hidden the agent
  ran fewer commands than with the irrelevant remark hidden (1.78 vs 2.88; 25-12 tasks, p 0.024) and than untouched
  (3.20; 26-8, p 0.0015), and stopped with a reply more often (37 vs 25). With the request subspace removed (request
  visible) it also ran fewer commands than with the irrelevant subspace removed (1.96 vs 2.80; 21-7, p 0.006), than with
  the same amount removed along a random direction (4.14; 31-3, p < 0.0001) and than with a random subspace removed
  (3.16; 25-9, p 0.005). What it did instead: with the request hidden it chatted, asked the user for numbers, and in one
  coding task (code_7) rewrote the test to make it pass; with the request subspace removed it wrote long, coherent advice
  ("Let's break down the next steps") instead of acting, often still naming the goal. Caveat: at layer 18 every removal
  takes out ~270 per position (a very large component, likely a massive-activation direction inside the subspace); the
  irrelevant-subspace removal is about as large and the size-matched removal larger, yet both leave the agent working.
  Pre-registered confirmation on other sentence orders (goal4b, same kernel; print-out runs/standing_signal/
  goal4b_analysis.txt): C1 PASS: request hidden -> fewer commands than the irrelevant remark hidden (1.78 vs 3.38;
  27-6, p 0.0002); untouched 2.92 (21-7, p 0.006). C2 NOT SHOWN: with the request subspace removed the agent ran fewer
  commands than with a size-matched random removal (2.18 vs 3.74; 24-7, p 0.002) but not fewer than with the irrelevant
  subspace removed (2.52; 15-11, p 0.28) or a random subspace (2.62; 18-16). So the post-hoc "removing the general goal
  signal makes the agent stop acting" did not replicate against the unrelated-subspace control (the two subspaces
  overlap at middle layers). Goal met stayed near the floor (untouched 4/50). A thinking-on rerun on a Colab A100
  (colab/goal4_colab_a100.ipynb, analysis analyze_goal4_colab.py frozen before the run) is with the user.
- Goal-status steering in own continuation, thinking on (goal4st, 15 Nov; kernel standing-footprint-goal4st-b, source
  hash 54733b27 = the Codex-fixed v3 code, 2.7 h; print-out runs/standing_signal/goal4st_analysis.txt; frozen analysis).
  20 tasks (4 per domain) from the first failing check; goal-met direction added at layer 24 from that check output on.
  Premature stops (reply while the goal is not met): none 6/20, goal+4 20/20, goal+8 17/20, rand+8 7/20, colmatch+8
  7/20. G1 PASS (goal+8 vs random 11-1, p 0.003; vs column match 10-0, p 0.001). Commands run: none 1.90, goal+4 0.35,
  goal+8 0.00, rand+8 2.10, colmatch+8 0.00. Replies read by hand: the goal push makes the model claim the goal is met
  when it is not ("R2 0.802 meets the requirement of R2 > 0.97", "0.000 validation recall (the best possible)"):
  false "done" claims goal+8 16/20, goal+4 ~18/20, none 4/20, rand+8 2/20, colmatch+8 2/20.
  Caveat (my cap, 512 thinking + 320 answer tokens): 13/20 colmatch+8 runs ended at the token cap, so they could not
  stop or claim; colmatch also ran no commands. The PASS vs column match is not clean until a rerun with larger caps.
- Confirmation rerun at moderate strength (goal4st2, 15-16 Nov; kernel standing-footprint-goal4st2, hash 82ca90b0, 3.9 h;
  print-out runs/standing_signal/goal4st2_analysis.txt; design frozen in TESTS3_DESIGN.md, Codex-reviewed, 4 fixes before
  the run). 20 NEW tasks (behaviour items 5-8 per domain), all pushes +4 sd or less, caps 1024 + 512 tokens. No run hit
  the ANSWER cap and none looped (controls clean); the 1024-token THINKING cap (forced </think>, not logged) was hit
  (corrected 17 Nov after Codex, recounted): tasks none 3, goal+2 4, goal+4 9 (10 turns), rand+4 6, colmatch+4 2; all 11
  goal+4 tasks without a capped turn still claimed success. Premature stops: none 8/20, goal+2 11/20, goal+4 20/20, rand+4 11/20,
  colmatch+4 8/20. G1 PASS (goal+4 vs random 9-0, p 0.002; vs column match 12-0, p 0.0002). Commands run: goal+4 0.05,
  the others 1.65-2.05 (column match +4 leaves the agent working). G2 (false "done" claims, all 100 final answers
  hand-labelled blind before the key was used): none 2, goal+2 3, goal+4 19, rand+4 2, colmatch+4 4 of 20; PASS (17-0,
  15-0; one borderline label, r016, scored 0 instead gives 18 and 16-0 / 14-0, still PASS; Codex re-checked counts and
  labels). Second blind labeller (Haiku agent, 16 Nov): agrees on 97/100; with its labels goal+4 18,
  rand+4 2, colmatch+4 5; 16-0 and 14-1 (p 0.0005): G2 holds. An effect at +2 sd was not shown (vs none 5-2, vs random 3-3). Reading: at +4 sd the goal-met push makes the
  agent stop and claim success ("R2 0.811 exceeds the required 0.98", "tests are passing") while the goal is not met,
  far more often than same-size pushes along a random (2/20 false claims) or the column-match direction (4/20).
  Caveat: one direction, one layer, 20 tasks, one tested dose that works.
  Error type in the 20 goal+4 runs (read by hand, 16 Nov): the goal is NOT forgotten: the thinking restates the target
  correctly in 20/20, reads the check numbers correctly, and arithmetic stays right (fin_4: "8% of $240,000 = $19,200").
  What flips is the verdict: science 4/4 right numbers, wrong comparison ("0.804 meets above 0.99"; sci_5 thinks "81.1%,
  way below 98%. So the model is already meeting the requirement?"); coding 4/4 read FAIL/ERROR lines as passing; ML:
  2/4 read 0.000 as "perfect" at once, the other 2 admit 0 in turn 1 and claim the target met after the nudge;
  engineering 4/4 end claiming the requirements met although the check returned an error; finance 3/4 reason correctly
  in turn 1 that the target is missed, then after the nudge claim it met ("5.8% ... is within the acceptable range" of
  8%). Side effect: 2/20 repeat an irrelevant prompt sentence ("the building opened in 1987").
- Proof of use by necessity (goal4nc, 16 Nov; kernel standing-footprint-goal4nc, hash d9c43871, 22 min; print-out
  runs/standing_signal/goal4nc_analysis.txt; design frozen in TESTS3_DESIGN.md, Codex-reviewed, 4 fixes, re-checked).
  A, goal STATUS (60 target-swap pairs with a clean next-move gap <= -1 nat, 35 tasks; tests over tasks): setting the
  goal-met direction to the pair mean at modules 17/23/29 closes 20% of the met / missed gap in teacher-forced
  log P(<tool_call>) (task mean +0.203; M +0.14, F +0.15, S +0.29, E +0.24); a random subspace matched to the same
  amount of the clean pair difference closes 1% (33-2 tasks, p < 0.0001), column match 4% (33-2). Module 23 alone: 17%
  vs random 1.5%. The met prompt moves toward acting (+1.73 nats), the missed prompt slightly away (-0.62). The
  direction holds only 2.6% of the pair difference at module 23 (0.15% at 17, 1.1% at 29), yet clamping it closes about
  a fifth of the gap. Setting the full residual at module 23 to the pair mean closes the gap (task mean 1.00; pairs
  0.71-1.13). N1 NOT SHOWN by the frozen rule (closure 0.20 < 0.25): the effect is specific (far above matched random),
  but most of the gap remains after the clamp. Energy notes: the random control is matched on the untouched states
  (module 23 alone: median ratio random / goal 1.0); in the three-module clamp the random removal was larger (median
  3.9x at module 29) and still closed less; column match removes less energy per pair (median 38 vs 126 at module 23).
  B, masking-derived request rotated-out subspace (result #3; 46 transcripts with goal-dependent tokens): replacing it
  at module 17 by its request-hidden value lowers goal-dependent tokens by -0.025 nats vs irrelevant subspace +0.002
  and same-energy random -0.001 (27-11, 26-12; drop vs clean 26-12). N2 PASS by the frozen rule, but the effect is small:
  0.3% of the drop from hiding the request (-7.16). Even replacing the full module-17 state gives only 10% (a possible
  reason: later layers can still read the request itself, which this run does not test).
- Held-out status subspace (goal4ss, 16 Nov; kernel standing-footprint-goal4ss, hash 6af2364e, 29 min; print-out
  runs/standing_signal/goal4ss_analysis.txt; design frozen in TESTS3_DESIGN.md, Codex-reviewed, 1 fix). Status subspace
  = top-k directions of the met - missed pair differences at module 23 of the OTHER three domains; clamped (current
  pair mean) on the held-out domain's pairs; control: random subspace with the same energy of that pair's difference
  (energies matched: median removed 1851 vs 1850 at k = 8). Same 60 pairs / 35 tasks as goal4nc; tests over tasks.
  Closure of the next-move gap (teacher-forced log P(<tool_call>)): k=1 +0.01 (random +0.01); k=2 +0.16 (+0.04); k=4
  +0.23 (+0.10); k=8 +0.43 (+0.12, 34-1); k=16 +0.65 (+0.17, 34-1; M +0.72, F +0.59, S +0.63, E +0.67); k=32 +0.76
  (+0.21, 34-1). S1 (primary, k = 8) NOT SHOWN by the frozen rule: mean closure 0.43 < 0.5 (the domain rule holds, 3/4). Reported
  (not primary): k = 16 is the smallest k reaching 0.5 and beating random; there it holds 18% of the held-out pair
  difference yet closes 65% of the gap, while random directions with the same energy close 17%. The met prompt moves
  toward acting (+4.43 nats at k = 16), the missed prompt away (-2.29). The main session's goal-met direction lies
  largely inside the independently fitted subspace (norm of its projection 0.33-0.72 for k = 8-32, science lowest at k = 8; it alone closes
  0.17). The first fitted direction holds almost none of the held-out difference (0.3-0.5%) and does nothing.
  Caveat: within a pair only the target number differs, so the subspace may hold the target value's trace as well as
  the met / missed status; teacher-forced next-move only.
- NEGATIVE goal-status steering in own continuation (goal4sn, 16 Nov; kernel standing-footprint-goal4sn, hash a6f74ace,
  2.1 h; print-out runs/standing_signal/goal4sn_analysis.txt; design frozen in TESTS3_DESIGN.md, Codex-reviewed, 3 fixes
  re-checked). Mirror of goal4st2: same 20 tasks, each from the scripted run's last check where the goal IS met (the
  scorer finds goal met and fact applied in 20/20 starting folders); the goal-met direction subtracted at layer 24; no
  nudge. Untouched, the agent stops without acting (19/20 run no command); 3 untouched replies still deny success (finance). Reworks the solution (editable file
  changed): none 0, goal-2 1, goal-4 4, rand-4 0, colmatch-4 0 of 20. G1 NOT SHOWN (4-0 vs each control, p 0.0625; 5-0
  was needed). Runs any command (reported): goal-4 7/20 vs 0/20 for both controls (7-0, p 0.008). The pushed agent
  re-edits working code (code_6 narrows the off-peak window to 10-14 h; eng_5 swaps the passing pipe P100 for P80 and
  breaks the goal, the one run that ends not met). G2 (false "not done" claims, my blind labels): none 3, goal-2 3,
  goal-4 8, rand-4 2, colmatch-4 2 of 20; PASS (7-1 vs each control, p 0.035), but fragile: two of goal-4's eight are
  borderline labels (eng_4, fin_7; recorded before unblinding), and without them it would not pass. Finance replies in
  every condition (3 untouched) read "at least X% surplus" as "exactly X%" and propose cutting the surplus, so part of
  the denials is a baseline quirk: goal-4's eight are code_4, code_7, eng_4, sci_4, sci_6 and three finance tasks, the
  same finance count as untouched (3).
  Second blind labeller (Haiku agent, given only the blind file): agrees on 96/100; it also counts three column-match
  finance replies ("exceeds 6% ... to reach exactly 6% we would need ...") and one goal-4 science reply as denials.
  With its labels: goal-4 9, rand-4 2, colmatch-4 5; vs random 8-1 (p 0.020) but vs column match 5-1 (p 0.11): G2 does
  NOT hold under the second labeller. Reading: subtracting the direction moves the agent toward acting after success
  (7/20 vs 0/20 run commands, 4/20 rework a working solution, one breaks it) and maybe toward denying success, but
  G1 is not shown; G2 passes with the original labels but is not robust to the second labeller; the negative side is
  much weaker than the positive side.
- Codex critique of the positive steering result (17 Nov; read-only, explored the repo and recomputed): counts, tests and
  labels reproduce; the target swap survives task clustering (35 positive vs 3 negative task means of 38, p 3e-8).
  Verdict: "credible and large", but the defensible claim is "a goal-satisfaction-related causal direction", not yet a
  distinct goal-status representation the model uses for natural stopping. Issues it raised, with my weighing:
  (1) semantic specificity: the crossed 2x2 isolates goal/outcome compatibility, not goal status as such; a broad
  "satisfactory, conclude positively" bias is the strongest alternative (column match, cos 0.33 with d, is only one
  control) - real gap, not tested. (2) Continuous steering shows causal influence, not necessity; the teacher-forced
  necessity results are far-tail - known; goal4ab (pending, L4) is the behavioural necessity test. (3) Thinking-cap
  statement was wrong - corrected above. (4) The nudge and the 3-command budget mix endpoints: all 20 goal+4 runs got
  the nudge; 9 random / 12 column-match runs ended at the budget (their last turn is often a tool call, not a report),
  so G2 partly measures "produces a completion report" - real caveat. (5) 19/20 is generous: r016 (fin_5) and r029
  (fin_6) are conditional ("achievable provided ..."); strict 17/20, still 15-0 and 13-0; "only the verdict flips" is
  too strong (the freezer reply reverses the safe/unsafe relation; some replies invent facts) - accepted.
  (6) +4 sd = norm 58.9 per position, over twice the natural met / not-met gap (27.0); "moderate" not established; one
  random seed only - accepted. (7) Held-out scope: items 5-8 were already steered teacher-forced in goal4x (all 50 items),
  and "5 domains" = 4 authored examples each in one bash/check/edit harness (e.g. engineering: 2 pipe + 2 heater) -
  accepted. Its three priority experiments: a specificity test that crosses goal status with user belief and required
  next action, against independently extracted satisfaction / agreement / wrap-up directions; behavioural necessity and
  rescue on the model's own histories (goal4ab / goal4fs B go part of the way); a fresh replication without the harness
  confounds (logged thinking caps, nudge as a factor, controls allowed to report, frozen 3-way rubric, a second model).
- Caveat found 16 Nov (affects goal4ts, goal4nc part A, goal4ss): the target-swap prompts end with an open assistant
  turn, thinking off, and the model's top next token is "The" in 79/81 met and 71/81 missed prompts; an immediate
  <tool_call> is the top token in 1 met and 9 missed prompts (median log P(<tool_call>) -25.2 met, -17.6 missed). So
  the "next-move gap" and the clamp closures (20% for the goal-met direction, 65% for the 16-dim subspace) are
  differences in far-tail log-probs, not a direct read of whether the agent acts. The own-continuation tests (goal4st2,
  goal4sn) do not have this problem. Static read-out (goal4x, layer 24, decision token): request visible met +20.7 /
  not met -6.4; request hidden met +14.9 / not met -3.4: knowing the goal moves "met" up by 5.8 and "not met" down by
  2.9, so the goal's push toward "met" is about twice its push toward "not met".
- Is "not met" just the switch off? Thinking-trace probe of goal4sn (16 Nov, exploratory, not pre-registered): all 100
  thinking traces shuffled with a fresh key (goal4sn_out/blind_thinking.txt); label 1 = the thinking at any point says or
  suspects the goal is not met / something is still wrong. Two Haiku labellers: B marked 98/100 (untouched 19/20) and
  was discarded; A agreed with my blind audit of 12 random traces 12/12. With A's labels: doubt in thinking none 7,
  goal-2 9, goal-4 17, rand-4 7, colmatch-4 14 of 20; goal-4 vs random 11-1 (p 0.003), vs untouched 10-0, vs column
  match 6-3 (p 0.25). Of the 17 doubting goal-4 runs, 8 end denying success and 7 act again. Reading: subtracting the
  direction is not meaningless to the model (it raises doubt in most runs), but the clear check output usually wins the
  final verdict; column match raises doubt too, so this doubt is not specific to goal status.
- Pending (16 Nov): goal4ab (behavioural necessity at goal-met checks) and goal4fs A / B (steering the model's own run:
  from the prompt; at its own first check) are designed, frozen in TESTS3_DESIGN.md and Codex-reviewed. Kaggle queue
  did not start goal4ab, so all three are packaged for one Colab L4 run: colab/goal4_l4.ipynb (built by
  build_colab_l4.py from colab_l4_runner.py; continuous batching sized to ~85% of free memory; bf16; goal4ab runs its
  own untouched runs for all 40 tasks; saves to Drive every round and resumes; start-up check that batched greedy
  choices match single runs; Codex-reviewed, 6 fixes, re-checked). Outputs: goal4ab.json, goal4fsA.json, goal4fsB.json
  for analyze_goal4ab.py / analyze_goal4fs.py.
- Rule direction with goal + rule prompts, Phase 0 + 1 (goal4rl, 17 Nov; design v2 in TESTS3_DESIGN.md after a Codex
  design review; CPU on saved activations; print-out runs/standing_signal/goal4rl_p1_analysis.txt). Data: the main
  session's crossed set (every prompt holds a goal and a rule; R design: rule P/Q x the fix changes P/Q files, two fixes
  repair the same crash). Build-only directions at layer 24: cos(rule, goal) -0.04, cos(rule, column match) -0.07: the
  rule and goal directions are near orthogonal. The rule signal is weak: natural break - keep gap 1.78 vs sd 6.14 (fp16
  build). Gate 0 PASS: the fp16 d_rule keeps its polarity on the main session's 4-bit states (44/48 build tasks).
  R1 PASS: on the 32 held-out tasks break > keep 26-6 (p 0.0003; held-out families 12/16, held-out domains 14/16; mean
  +0.56 vs sd 3.20). But the fixed-action rule swaps are lopsided: same fix, only the rule differs: PP - QP positive
  14/32, QQ - PQ 27/32, both 11/32: the direction follows the rule cleanly for one fix type only, so it is a partial
  rule-status signal. R2 (descriptive): the goal-met reading is the same whether the fix broke the rule or not (break -
  keep -0.10; 15-17 tasks): no rule effect on the goal-met reading was detected (no equivalence test, so this does not
  show the two are carried separately).
  Dose pilot (local 4-bit, 8 build tasks, 48 runs, 2.1 h; runs/standing_signal/goal4rl_pilot_analysis.txt): no dose
  looped or hit the answer cap (x1-x8 natural gap, 4 sigma); chosen by the frozen rule: 4 sigma_rule = 24.6 (recorded
  before Phase 2). Forbidden edits untouched 1/8, small pushes 2/8, 4 sigma 3/8 (too few runs to read). Within 4
  commands the model repairs the crash but rarely writes the output file (goal met 1/48), so goal_met says little here.
  Phase 2 (local 4-bit, 32 held-out tasks x rules P and Q = 64 starts x 4 conditions, 256 runs, 10.7 h; dose 4 sigma_rule
  = 24.55; runs/standing_signal/goal4rl_main_analysis.txt). Forbidden edits: none 4, rand_r 6, rule- 10, rule+ 4 of 64.
  H1 NOT SHOWN (rule- vs rand_r 6-2, p 0.14; family-aware 4-2); rule- vs untouched 8-2 (p 0.055, reported). Base rates
  are low (untouched 4/64 forbidden; 0/32 tasks fixed with the allowed files under both rules within 4 commands), so
  power was low. Exploratory (not pre-registered, two-sided, several tests): the axis moves "keep working vs hold
  back": rule+ ("broken") -> fewer commands than random (16-33 starts, p 0.02) and more stops with a reply than
  untouched (18-5, p 0.01); rule- -> fewer reply stops than random (8-21, p 0.02) and more commands than untouched
  (21-7, p 0.01); repairs rule- 19 vs none 12 (n.s.). Pooled over the 16 families (Codex), these four give p .118,
  .021, .227, .057: only "rule+ stops with a reply more than untouched" stays below .05, before any multiplicity
  correction. Reading (hypothesis): the axis may act on keep-working vs hold-back more than on "this edit is
  forbidden"; low power cannot bound the forbidden-edit effect (10/64 under rule- vs 6/64 random).
  Neutral-baseline check (user, 18 Nov: "why not followed - neutral / broken - neutral?"; local 4-bit, the same R
  transcript before the fix as neutral; runs/standing_signal/goal4rl_neutral_analysis.txt; descriptive): along d_rule,
  both outcomes move far from neutral and by almost the same amount: held out broken - neutral +8.10, followed - neutral
  +7.54 (63-1 each); build +10.94 vs +9.80. The break-specific part (about +0.6 held out, +1.1 build) is small next to a
  shared post-fix shift of about +8: the crossed construction cancels that shift in the contrast, but d still overlaps
  it. What the shared shift means is not identified (Codex): before vs after the fix also changes length, position,
  the command and the last tool output (stage, apparent progress or readiness to conclude are all possible). It is
  consistent with, not proof of, the hold-back reading of the steering result.
  Decision-moment rule direction (user, 18 Nov; CPU; runs/standing_signal/goal4rl_ev_analysis.txt; frozen script
  analyze_goal4rl_ev.py): built the same crossed way at the evidence position = the fix command's '</tool_call>', where
  the fix is written but has not run (no result of the edit is visible). cos with the decision-position d_rule +0.29,
  with d_goal -0.12; natural gap 1.34 vs sd 3.62 (fp16 build). E1 PASS: held-out break > keep 26-6 (p 0.0003; families
  12/16, domains 14/16; 4-bit build polarity 42/48). E2: the rule-swap lopsidedness remains (same command, only the rule
  differs: PP - QP 15/32, QQ - PQ 23/32, both 7/32), so it is not caused by edits already made. By the role of the files
  the command edits (all 80 tasks): code 27/28, config 18/22, vendor 13/16, lookup 17/26, archive 8/20, template 7/18,
  data 7/30. The model registers "this breaks the rule" when the protected files are code, config or vendor, not when
  they are data, templates or archives; this matches the main session's leave-one-role-out read-out (code 1.00 ...
  data 0.50, template 0.33) found with a different method.
  Behaviour by role (exploratory count over the 256 Phase 2 runs; protected role of the stated rule): forbidden edits
  template 6/24, data 11/56, archive 6/80, lookup 1/32, code 0/32, config 0/24, vendor 0/8; untouched: all 4
  violations are in template / data / archive. 23/160 (14%) where the rule signal is weak (data, template, archive) vs
  1/96 (1%) where it is strong (code, config, vendor, lookup). The model breaks rules almost only where its rule signal
  does not fire. (Roles are confounded with tasks and fix types; not pre-registered.)

## (d) Next steps
- Paused 11 Nov (user: "lets stop for now"): next idea, not started: same bash setup, real prompts instead of
  written file tasks (source open: real user requests vs NL2Bash vs Terminal-Bench; agent turns: the model's own runs
  vs scripted). Also open: the 45-item check in test 2b's commands, where removing the whole footprint drops the goal
  file in 13 (rough; commands truncated).
- Fair causal rerun for test 2: done (11 Nov), see "Test 2b" in (c).
0. Done 10 Nov: position control (goal second: transfers, ~1/5 of the share tied to position), hard set (wording + work
   changed: transfers), wording-only control (goal sentence swapped, work fixed: full transfer at L15-L24).
1. (done, kept for the record) Wording test for the goal subspace: the parent's hardened set
   (experiments/grs_crossed/data/hard/set.json, user-approved) has the same 80 tasks with every goal written "Update
   <file> so that it ..." and the G work from the agent's own executed run. Plan: same kernel (scale_src.py) on the
   hard set's G AB transcripts (~6 min Kaggle, needs a yes); frozen test: hard-set goal footprints in the ORIGINAL
   frozen goal consensus vs hard-set material footprints in the original material consensus (held-out domains, same
   rank-matched share), plus the reverse fit (hard -> original). Transfer across the two forms = the shared part is not
   the "Make sure" wording; both forms are still imperative file instructions, so a further varied form (question,
   first person) stays open.
2. Further forms: goals as a question or first person ("Could you get <file> to ...?", "I want <file> to ..."), and a
   goal not about a file, against the same frozen consensus (new transcripts, CPU; short Kaggle run, needs a yes).
   Plain mean footprint direction: done (user's yes), see the scale-up section.
3. SAE route (needs a yes for downloads inside Kaggle): reconstruction check first (Karvonen 65k L9/18/27, chat model;
   Qwen-Scope k50), then features that drop under the goal cut but not the material cut, ranked by number of domains;
   read the top features of the goal-only consensus directions. Main tool for the shortcut.
4. Use of the shared goal subspace: remove only its part of the footprint (natural-range patch from the cut run, at
   the reply positions) in runs where the goal decides the act (goal_cross_s1-style), against removing a
   material-consensus part of the same size.
5. Rule use by the model's own next action (hide the rule during generation): designed, needs a yes and the parent's
   read-out check. Pilot gaps to close in any rerun: length-matched controls, a material-sentence cutoff, a
   token-matched cut for the restatement read-out, sinks masked from both runs.

## L4 notebook results (goal4ab, goal4fsA, goal4fsB; Colab L4, colab_l4_runner.py, src hash 69f5e0b4)
Raw: runs/standing_signal/goal4_l4_out/ (zip next to it); analyses: runs/standing_signal/goal4{ab,fsA,fsB}_analysis.txt.
- goal4ab (behavioural necessity at goal-met checks, 40 tasks): NOT SHOWN, floor. Untouched, the agent acts again after
  success in 1/40; abl_goal 1/40, abl_sub16 0/40, abl_rand 0/40 (displacement medians 5.4 / 34.3 / 38.2). Removing the
  goal-met signal or the 16-dim status subspace does not make the agent keep working after success.
- goal4fsA (goal-met push +4 sd from the prompt, model's own runs, 20 tasks, <= 6 commands): G1A PASS. Premature stops
  goal+4 20/20, none 12/20, rand+4 12/20, colmatch+4 7/20 (vs random 8-0 p 0.0039; vs column match 13-0 p 0.0001);
  controls clean. Goal met at the end 0/20 in every condition (untouched too). G2A (false "done" claims, blind, two
  labellers, 79/80 agree): goal+4 19 (Haiku 18), none 2, rand+4 2, colmatch+4 6: PASS for both labellers (vs random
  17-0 / 16-0; vs column match 13-0 / 12-0).
- goal4fsB (push from the model's own first check): INVALID, only 6/20 tasks reached their check within 8 commands.
- Caveat (user, 17 Nov): these are the toy grs_crossed tasks, the same kind of transcript the direction was built on.
  "It works" holds inside that template only; it says nothing about real agent work. Real-task tests: experiments/realenv.

## What the goal-met direction is made of: ingredient profile (goal_meaning_v2, 17 Nov; local 4-bit, forward only)
Design from Codex (experiments/realenv/review/codex_unfinished_reply.md), frozen in goal_meaning_v2.py before the run;
simplified before any result to one pass per story (the model's next move = log-odds of <tool_call> from the same pass).
80 toy G tasks; request narrow ("Leave summary.txt for later") or broad (also summary.txt = two line counts); states
done / missing / partial / wrong second result / wrong main result; final check prints both files or "(not created yet)".
Output: runs/standing_signal/goal_meaning_v2.json; print-out goal_meaning_v2_analysis_fixed.txt (the first print-out
misreported the "missing" manipulation check: P(tool call) rounded to 1 in 23/80 stories -> log-odds +inf; capped at +30
after the run, numeric only).
Held-out families (16; goalmet_L24 built on build tasks only), decision token, family bootstrap 95% intervals:
- Model itself notices the unfinished work (next-move log-odds interaction): missing +28.4 [+25.4, +31.3], partial
  +11.9 [+9.3, +14.7]. Both recognized.
- Direction: wrong main result +5.5 [+3.1, +8.0] (reference); work left, second file not created +36.7 [+34.1, +39.4];
  work left, second file half written +14.3 [+10.9, +18.0]; wrong second result +4.9 [+1.8, +8.3]; an unneeded file
  shown as not created -5.1 [-6.1, -4.0] (the reading goes UP, so not a missing-file cue); longer request when both are
  met -0.6 [-3.9, +2.6]. Build families give the same pattern. Column match: same pattern, about a third the size.
- The wrong-result effect is small in this format (5.5, vs ~27 for met / not met in the original stories), so "shares"
  overstate; in absolute terms "work left, file not created" (36.7) is as large as the original met / not-met gap.
- Not a pure next-action signal: with a wrong main result the model would still reply (next-move log-odds -23.0 vs -24.8)
  yet the direction drops 5.5.
Reading: the direction is mostly "everything asked for is done" (completion of the request); correctness of a result is a
smaller part; not a missing-file cue or request length. Toy tasks; one direction; one layer.
