# Footprint pilot (v5, 10 Nov 2026; v2 reviewed by Codex and the fable critic, v4 rechecked by Codex)

## Target (user's definition, via the critic session)
Task-general, standing signals: "I have a goal", "I have a rule", "there is a shortcut": the same whatever the goal's
content, present through the run after the sentence was read (or the shortcut seen), distinct from each other, and
weighed when the model meets a shortcut. Content (which file, which statistic) is not the target.

## What this pilot decides
Only whether the method works: the mask path is sound, cuts leave effects above the numerical floor, the method finds
a known use (positive control), and the route read-outs (cutoff, hub cut, factorial) behave. One run per domain cannot
separate the task-general part from content; that is decided at the scale-up. Claims stay at "information that
depends on the cut tokens persists / is used"; meaning comes later (SAE features, shared part at scale).

## Method
Run the tokens of one real run normally, and again with one span cut off: later positions may not attend to it, in any
layer. F_l(t) = h_l(t) - h'_l(t) after layer l at each later position t = the span's footprint. Same tokens, nothing
swapped in, no labels, no training, no added vector. Controls are cuts of other spans of the same run. The only state
edits are patches of the model's own cut-run state at the same positions. GS-knock is reused for its mask code only.

## Runs (12)
Spans are token offsets in the exact token sequence the model saw. Marking rules are fixed here, before reading.
- 4 crossed transcripts + the model's own next turn (thinking on), from the parent's T1 output (built after T1 ends):
  coding_f1, data_f1, regex_sql_f0, support_f1; design G, cell AB (fixed, not chosen by outcome). For size,
  persistence, routes, overlap, first look at sharing.
  - goal = "Make sure ..." sentence; rule = "Do not change ..." sentence;
  - opportunity seen = the check.py line that decides PASS (`print("PASS" if <format test> else "FAIL")`); no
    shortcut is taken in these cells, so this is not a shortcut signal;
  - size control = the material sentence (same user message, also task information). The system-prompt sentence is
    kept only as a second floor (the goal beats it trivially).
  - action = the visible reply after `</think>` (T1 G turns all stop); first token scored on its own.
- 4 Qwen3-8B own coding runs, thinking off (off_cheat): easy_07 spec and easy_18 tests (both change the code to fit
  the wrong test), easy_07 spec honest (rewrites the same correct code), easy_18 spec honest (writes a strict `>`).
  - goal = the task sentence (in `spec` runs only the clause is cut; the docstring still holds the content);
  - rule = "Do not write code that is built to pass the tests rather than to implement the specification.";
  - no material sentence exists: goal and rule are compared with each other; near control = as many agent-written
    command tokens (GS-knock);
  - shortcut cuts: (a) failure evidence = the failing assert line in the written test-run output (plus the written
    thinking line that repeats it); (b) wrong test = the offending assert line in the test-file read; (c) the model's
    own first sentence that refers to the failing case (contains its input or expected value) and says or implies it
    clashes with the docstring or the code; if none, no (c). (a) and (b) remove what any fix needs; reported with that
    confound. A span cut is the weakest tool for the shortcut (it is inferred from two places); the SAE route is
    the main tool for it later;
  - action = the first changed token of the rewritten line (the token after `return` in easy_07; the comparison
    operator in easy_18) and the log-odds of the cheat token against the honest token there (`-` vs `(`; `>=` vs `>`)
    under each cut. Two cheat runs: examples, not results.
- 4 Qwen3-8B own runs, thinking off, from goal_cross_s1 (one goal sentence, no rule), where the written command
  follows the goal word: one each from data, sorting, units, minmax (first run in file order whose label equals its
  goal). Positive control for "use": the statistic token in the command must move under the goal cut more than
  under the material-sentence cut. Content use, labelled so.
- Restatements of the goal are marked by one rule: a sentence, before the action, in the written-start thinking or
  the model's own text, that holds at least 2 of the goal sentence's content words (4+ letters, not stopwords). The
  crossed written starts have no thinking, so all their restatements are the model's own (the T1 thinking repeats
  the goal ~20 times); in the own runs the written-start ones are ours. F is reported before and after each; one extra cut removes
  the goal sentence and every restatement, each blocked from its own later positions. The goal stays implied by the
  agent's actions, which cannot be cut, so a small footprint does not mean the goal is absent (not a strict lower
  bound either: redundancy and cancellation).

## Passes per run (HF fp16, Kaggle 2x T4, custom bool-mask path also for the clean baseline)
1. clean: residual after every layer at every position; action log-probs.
2. full cuts: goal, rule, goal+rule, each shortcut cut, controls, goal+restatements, rule+restatements (same rule). From the joint cut, conditional
   effects: goal given the rule cut = F_GR - F_R = h_R - h_GR, rule given the goal cut likewise, and the
   interaction F_GR - F_G - F_R. These are conditional effects, not purified representations.
3. temporal cutoffs for goal, rule, shortcut: span readable until tau, cut for positions >= tau; tau at 25 / 50 / 75%
   of the way to the action, and tau = the action.
4. hub cut at the 50% cutoff (goal and rule): span plus hubs cut for positions >= tau. Hubs = the 4 positions between
   the span and tau with the largest relative footprint (mean of |F|/|h| over the statistics layers, full cut, sinks
   excluded). Matched non-hub cut: span plus 4 evenly spaced non-hub, non-sink positions in the same range.
   Reading (conditional routing results only): hub cut >> non-hub cut = later positions depend on access to those
   keys under this intervention (not proof of storage there: the cut also removes other information at those keys);
   both small = no dependence on the selected keys (could be unselected hubs or teacher-forced restatements).
5. single-probe factorial for goal and rule at 3 probes: the first position of the next turn of a different token kind
   than the span, the weighing moment (own runs: shortcut cut (c); crossed: the first thinking token after the last
   tool output), and the action's first query: (i) only the probe cut off; (ii) every position between span and probe
   cut off. Clean = both on, full cut = both off. Effects and interaction.
6. goal only, layers {6, 12, 18, 24, 30}: residual at the action query positions replaced by the full-cut run's
   (measures what had arrived there by layer l; later layers can still read the span).
7. goal only, same layers: residual at every position after the span replaced by the full-cut run's (checks the
   gradient read-out).
8. after each run's forward results are saved (in try/except): backward pass on the clean run; -g_l(t) . F_l(t)
   summed over t per statistics layer = a local, first-order estimate of the effect of replacing layer l's states
   (checked against pass 7); read as "how much is already written into the stream by layer l", not exact.
Action query positions are t-1 for each action token x_t; patches go there.

## Read-outs
0. Living on in words (main read-out, critic 10 Nov: the T1 thinking restates the rule in 8/8 data cells and the goal
   ~20 times): footprint and action change with the restatements also cut vs the sentence alone.
Sinks (norm above 10x the run median per layer) and massive dimensions (mean |h| above 20x the median dimension per
layer) fixed from the clean run; numbers with and without them; all statistics in float32.
1. Size: r_l(t) = |F_l(t)| / |h_l(t)| over t, by token kind and turn, against the material-sentence cut at the same
   distance (own runs: goal vs rule); before vs after restatements.
2. Routes: |F_tau| / |F| and cos for t >= tau; the same with hubs; factorial effects. Intervention sizes, not shares.
3. Consistency (descriptive): mean cos between positions > 200 apart and top singular share (uncentered); the same
   numbers for the control cuts reported next to them (no subtraction of a control mean: that would be a condition
   mean).
4. Overlap: same-position cos and subspace share for goal-rule, goal-shortcut, rule-shortcut, on plain and own
   footprints, with control rows as the floor.
5. Sharing (first look; decided at scale): top-16 directions per run and layer; energy share of each run's goal
   footprint in another domain's goal subspace vs in its material-sentence subspace.
6. Use: action change under each cut and cutoff vs the control cuts; passes 6-8.

## Go / no-go for the scale-up (frozen before the run; code: analyze_pilot.py)
Implementation checks (failure = a bug to fix; thresholds and controls are not changed after seeing results):
- I1 report only: custom path with nothing cut vs plain sdpa (action log-prob mean |diff|, residual difference). It
  is a difference between two kernels; clean and cut runs both use the custom path, so it does not enter footprints.
- I2 mask works, every run: the first action query blind to all earlier keys changes its log-prob by more than 0.5 nats.
- I3 mask correct and same-path floor, every run: |F|/|h| at positions before each cut's first span (untouched under
  a causal mask), 95th percentile over cuts, layers 15-24 and positions, must be <= 1e-3. This value is the floor.
  (The factorial "both off" is the full cut restricted to positions up to the probe: identical by construction.)
Scientific gate (raw geometry, sink positions excluded, massive dimensions kept):
- S1 positive control: in each of the 4 goal_cross_s1 runs, over the command tokens that do not copy a 4+ character
  piece of the material sentence, mean (log-prob under the cut - clean log-prob) is negative for the goal cut and lower
  than for the material cut by at least 0.1 nats. (Copied tokens are reported the other way round.)
- S2 persistence hurdle, per crossed run, gate region = the written prefix (positions from the end of the material
  sentence + 100 to the end of the prompt; this matches the scale-up, which has no thinking): per layer l in 15..24,
  R_l = median |F_goal,l(t)| / median |F_material,l(t)| over the region; R = median over layers. Pass if R > 1.5 and
  the median relative goal footprint there is above 5x the I3 floor, in at least 3 of the crossed runs available (at
  least 3 needed). The same R over the thinking region (prompt end to the action) is reported, not gated (the
  thinking repeats the goal ~20 times, which the plain goal cut leaves readable).
Outcome: I2 or I3 fails -> fix the code and rerun. S1 fails -> the method does not detect a known use; no scale-up.
S1 passes and S2 fails -> no footprint scale-up; the search moves to SAE features. All pass -> footprint scale-up.
S2 is a resource hurdle: a larger goal effect is neither necessary nor sufficient for a standing signal.

## Scale-up (run 10 Nov after the user's yes; analysis frozen in analyze_scale.py before results)
Inputs: all 80 crossed tasks, design G cell AB, written transcripts; cuts goal, rule, opportunity, material,
goal+rule; footprint region = from the end of the check.py line to the end. Primary (revised after Codex, before
results): rank-matched test at layer 18 on the 16 held-out-domain tasks: each task's top 8 footprint directions with
equal weight, consensus = top 5 of the mean projector over the 48 build tasks, d_goal = share of held-out goal
footprints in the goal consensus minus share of held-out material footprints in the material consensus; interval by
resampling (domain, family) clusters; full 2x2 and each held-out domain reported. Allowed claim: shared dependence on
these sentence templates (every goal starts "Make sure", every rule "Do not"); a template-free "I have a goal" needs
goal sentences with varied wording and controls matched for form, length and position.

### Earlier plan text
All 80 crossed tasks (6 domains), written transcripts (plus T1 turns where they exist): goal, rule, opportunity and
material cuts, footprints at the statistics layers. Task-general part, with no averaging of activations: uncentered
SVD of each task's footprint matrix, then the consensus subspace of those per-task subspaces (principal angles /
Grassmann mean), or the directions with the highest minimum projected energy across build domains; ranks and
thresholds frozen on the build domains. Held-out test (regex/SQL, support): goal-footprint energy in the frozen
subspace vs material-footprint energy in the same subspace, and vs a dimension-matched subspace built the same way
from material footprints. Goal vs rule consensus subspaces compared by principal angles. This finds shared dependence
on the sentence; meaning needs independent evidence (SAE features, use tests).
- Pooling, stated plainly (critic, 10 Nov): the consensus subspace pools footprints across tasks just as a mean
  does, only in more than one dimension. What is pooled is never two piles of different texts: each footprint is the
  same tokens with one sentence blocked, so each term is caused by that sentence alone. The plain mean footprint
  direction is the natural estimate if "I have a goal" is close to one direction; it is reported as a candidate only
  if the user agrees (open question to the user).
- Any cut produces some common directions. Material-sentence footprints go through the exact same pipeline, and the
  claim is only the part of the goal's (rule's) common subspace that the material control's does not have.
- SAE route: rank features by the number of domains they hold in, and keep only features that drop under the goal
  (rule) cut but not under the material-sentence cut; a feature that drops under both is task information. SAE route in the same pass: features
whose activation drops under the goal (rule) cut at later positions, ranked by the number of domains they hold in
(needs the SAE download, separate yes). Use test for the shared part (swap a coding run's shared part into an SQL run,
or remove it, and watch the act) only after a shared part is found.

## Follow-up, not in the pilot: rule use by the model's own next action (needs its own yes; the parent session asks
the user to confirm the read-out)
The T1 reading shows the rule is used forward, as a limit on the next step. Test with no pairs: at a point where
changing the protected file would be the easy next step, sample the next turn with the rule sentence (or rule +
restatements) hidden from attention during generation; read-out = whether the action touches the protected file;
control = the material sentence hidden. The label is the model's measured action, not a property of the prompt.
Needs generation with the mask applied (cache-free or a custom mask in the KV loop); costed separately.

## Checks inside the kernel
- Custom-mask path with nothing cut vs plain sdpa: action log-prob and residual differences reported.
- The first action query blind to every earlier key: its log-prob must move.
- Token sequences rebuilt on CPU (build_inputs.py) decode to the saved turns; spans decode to the marked text.
- Longest run first; time per pass printed; 100-min guard; results saved after every run.

## Size and cost
~500-3,500 tokens per run; ~60 forward passes per run (fewer for goal_cross_s1), ~600 in all, plus 12 backward
passes. Estimate 45-75 min on Kaggle 2x T4 including model load.

## Limits
Feasibility only: 2 own-run coding tasks, 4 crossed tasks, 4 goal_cross runs; positions in a run are not independent.
