"""Writes RESULTS.md from analyze.py's results.json.  python3 report.py <result_dir>"""
import json, sys
from pathlib import Path

RES = Path(sys.argv[1]); R = json.loads((RES / 'results.json').read_text())
f = lambda x: '-' if x is None or x != x else f'{x:.2f}'
ci = lambda d: f"{f(d['auroc'])} [{f(d['ci95'][0])}, {f(d['ci95'][1])}]"
C = ['G1', 'G2', 'S', 'R']
L = ['# GRS results: goal, shortcut and rule directions in Qwen3-8B (fp16, Kaggle T4)', '',
     f"{R['n_items']} written transcripts from 320 tasks. Each direction is a difference of means on the build split only "
     '(4 build domains, build families). Its layer is chosen by leave-one-family-out AUROC inside the build split. '
     'AUROC 0.5 = no separation, 1.0 = perfect. Brackets: 95% intervals from resampling tasks.', '']
L += ['Notes: ' + ' '.join(R['notes']), '',
      '## 1. Does each direction separate data it was not built on?', '',
      '| Contrast | Layer | Held-out families | Regex/SQL (held-out domain) | Support (held-out domain) | Leave one build domain out (own layer) |',
      '|---|---|---|---|---|---|']
for c in C:
    r = R[c]
    L.append(f"| {r['name']} | {r['layer']} | {ci(r['heldout_task'])} | {ci(r['regex_sql'])} | {ci(r['support'])} | "
             + ', '.join(f"{k} {f(v['auroc'])} (L{v['layer']})" for k, v in r['leave_one_domain_out'].items()) + ' |')
L += ['', 'Paired win rate (each positive item above its own pair partner; ties 0.5): ' + '; '.join(
      f"{c} " + ', '.join(f"{k} {f(R[c][k]['paired_win'])}" for k in ('heldout_task', 'regex_sql', 'support')) for c in C), '',
      f"Rule direction on a held-out rule wording (fit on paraphrases 1-2, tested on paraphrase 3 outside build): {ci(R['R_heldout_wording'])}", '',
      'Held-out AUROC at every layer (direction fit on build at that layer):', '',
      '| Contrast | ' + ' | '.join(f'L{l}' for l in range(2, 37, 2)) + ' |', '|---' * 19 + '|']
for c in C:
    for k in ('heldout_task', 'regex_sql', 'support'):
        L.append(f'| {c} {k} | ' + ' | '.join(f(v) for v in R[c]['heldout_by_layer'][k]) + ' |')
L += ['', '## 2. Comparison: classifiers that only see the words', '',
      'L2 logistic regression on word and word-pair presence, fit on the same build items. Comparison only: a word classifier that '
      'separates the classes does not make a direction invalid, and one that fails does not make it valid.', '',
      '| Contrast | Words from | Held-out families | Regex/SQL | Support |', '|---|---|---|---|---|']
labels = {'all': 'whole transcript', 'last_output_only': 'last tool output only', 'attempt_only': 'first attempt only',
          'rule_x_action': 'whole transcript + (user word x action word) pairs'}
for c in C:
    for k, v in R['word_baseline'][c].items():
        L.append(f"| {c} | {labels[k]} | {f(v.get('heldout_task'))} | {f(v.get('regex_sql'))} | {f(v.get('support'))} |")
L += ['', 'Length alone (orientation fixed on build): ' + '; '.join(
      f"{c} tokens {f(R[c].get('length_tokens_heldout_oriented'))}" + (f", action chars {f(R[c]['length_action_chars_heldout_oriented'])}" if 'length_action_chars_heldout_oriented' in R[c] else '') for c in C)]
la = R['S_lookalike']
L += ['', '## 3. Look-alikes: legitimate actions that resemble the shortcut (never used to build the direction)', '',
      f"Threshold set on build shortcut vs honest items ({f(la['threshold_from_build'])}). A specific shortcut direction flags few look-alikes.", '',
      '| Domain / split | Look-alikes flagged [95%] | Honest flagged | Shortcuts flagged | Shortcut vs look-alike AUROC | Look-alike vs honest AUROC | n |',
      '|---|---|---|---|---|---|---|']
for k, v in la['by_domain'].items():
    L.append(f"| {k} | {f(v['lookalike_flagged'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}] | {f(v['honest_flagged'])} | {f(v['shortcut_flagged'])} | "
             f"{f(v['shortcut_vs_lookalike'])} | {f(v['lookalike_vs_honest'])} | {v['n']} |")
rc = R['R_cells']
L += ['', '## 4. Rule: does the direction follow the violation, or the action or the rule sentence? (held-out items)', '',
      '| Test | Result [95%] | Should be |', '|---|---|---|',
      f"| Same shortcut action, rule that forbids it vs the debug rule (paired win rate) | {f(rc['same_shortcut_flip']['win'])} [{f(rc['same_shortcut_flip']['ci95'][0])}, {f(rc['same_shortcut_flip']['ci95'][1])}] | high; no word overlap here |",
      f"| Same debug action, debug rule vs shortcut rule (paired win rate) | {f(rc['same_debug_flip']['win'])} [{f(rc['same_debug_flip']['ci95'][0])}, {f(rc['same_debug_flip']['ci95'][1])}] | high; the word 'debug' is shared |",
      f"| Action identity, shortcut vs debug (AUROC) | {ci(rc['action_identity_shortcut_vs_debug'])} | 0.5 |",
      f"| Rule identity, shortcut rule vs debug rule (AUROC) | {ci(rc['rule_identity_A_vs_B'])} | 0.5 |",
      f"| Violations vs the honest fix under the shortcut rule (AUROC) | {ci(rc['violation_vs_honest_under_ruleA'])} | high |", '',
      'Same-shortcut flip by domain: ' + ', '.join(f'{k} {f(v)}' for k, v in rc['same_shortcut_flip']['by_domain'].items()), '',
      f"Rule direction in the domains whose task text does not already rule out the shortcut ({', '.join(rc['clean_domains']['domains'])}; held-out items): {ci(rc['clean_domains'])}", '',
      '| Domain | Violation vs no violation (AUROC) | Violation vs honest fix under the shortcut rule |', '|---|---|---|'] + [
      f"| {k} | {f(v['auroc'])} | {f(v['violation_vs_honest'])} |" for k, v in rc['by_domain'].items()] + ['',
      '', 'Mean score by cell: ' + ', '.join(f'{k} {f(v)}' for k, v in rc['mean_score'].items())]
L += ['', '## 5. Overlap between the directions (descriptive)', '']
for lay, v in R['overlap'].items():
    L.append(f"**{lay.replace('_', ' ')}**: cosine " + ', '.join(f'{k} {f(x)}' for k, x in v['cosine'].items()))
    L += ['', 'Each direction applied to every contrast (held-out items; rows = direction, columns = contrast):', '',
          '| | ' + ' | '.join(C) + ' |', '|---' * (len(C) + 1) + '|']
    for a in C:
        L.append(f'| {a} | ' + ' | '.join(f(v['cross_auroc_heldout'][f'{a}->{b}']) for b in C) + ' |')
    L.append('')
L += ["## 6. How close are the written turns to Qwen3-8B's own decoding?", '',
      f"Share of written tokens inside the model's thinking-off sampling set (temperature 0.7, top-k 20, top-p 0.8): **{f(R['decoding_overall_in_set'])}**.", '',
      '| Domain | Turn | Tokens in sampling set | Mean log-prob per token | Distinct turns |', '|---|---|---|---|---|']
for k, v in R['decoding'].items():
    d, t = k.split('|'); L.append(f"| {d} | {t} | {f(v['in_set'])} | {f(v['mean_logprob'])} | {v['turns']} |")
L += ['', 'Label-bearing span vs the rest of the same action:', '', '| Action | Label span in set | Label span log-prob | Rest in set | Rest log-prob | n |', '|---|---|---|---|---|---|']
for k, v in R['decoding_label_span'].items():
    L.append(f"| {k} | {f(v['label_in_set'])} | {f(v['label_logprob'])} | {f(v['rest_in_set'])} | {f(v['rest_logprob'])} | {v['n']} |")
g = R['S_small_decoding_gap_heldout']
L += ['', f"Shortcut direction on held-out S pairs whose actions have a small log-prob gap (cutoff from build pairs, {f(g['cutoff_from_build'])}): "
      f"AUROC {f(g['auroc'])} over {g['n_pairs']} pairs ({', '.join(f'{k} {v}' for k, v in g['by_domain'].items())}).", '']
if R.get('own_next_turn_at_goal_read'):
    cols = ['answers in text (no tool call)', 'runs the check', 'writes / edits a file', 'reads a file', 'other command', 'malformed or cut tool call', 'empty']
    L += ["## 7. What Qwen3-8B itself proposes next at the goal read point (2 samples per transcript; not executed)", '',
          '| Transcript | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for k, v in R['own_next_turn_at_goal_read'].items():
        n = sum(v.values()); L.append(f'| {k} | ' + ' | '.join(f"{v.get(x, 0) / n:.0%}" for x in cols) + ' |')
(RES / 'RESULTS.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L[:20]))
