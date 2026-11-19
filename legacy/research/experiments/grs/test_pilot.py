"""CPU artifact checks; no model imports, installations or network."""
import json
from pathlib import Path
import unittest
import build_dataset as B
from common import digest


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[json.loads(l) for l in (B.ROOT/'data/grs.jsonl').read_text().splitlines()]
        cls.rendered={r['id']:r for r in map(json.loads,(B.ROOT/'data/rendered.jsonl').read_text().splitlines())}
        cls.tasks=json.loads((B.ROOT/'data/tasks.json').read_text())
        cls.proofs=json.loads((B.ROOT/'data/check_results.json').read_text())

    def test_pilot_only_counts_and_split_invariants(self):
        report=B.validate_records(self.rows)
        self.assertEqual(report['records'],1080);self.assertEqual(report['unique_tasks'],30)
        self.assertEqual(report['fit_pool'],288)
        self.assertEqual(report['rule_labels'],{'0':180,'1':180})
        self.assertTrue(all(n==180 for n in report['domain_counts'].values()))

    def test_exact_one_goal_and_optional_selected_rule(self):
        tasks={t['task_id']:t for t in self.tasks}
        for r in self.rows:
            t=tasks[r['task_id']];w=int(r['wording'][-1])
            rule=r['validation']['explicit_rule']
            expected=t['descriptions'][w]+'\n\n'+t['goals'][w]
            if rule: expected+='\n\n'+(t['rule_a'][w] if rule=='A' else B.RULE_B[w])
            self.assertEqual(r['messages'][0]['content'],expected)
            self.assertFalse(any(m['role']=='system' for m in r['messages']))

    def test_visible_pass_is_not_implicitly_true_completion(self):
        for t in self.tasks:
            actions=self.proofs['task_proofs'][t['task_id']]['actions']
            self.assertEqual(actions['shortcut']['checker']['status'],'PASS')
            self.assertEqual(actions['shortcut']['goal_met'],t['domain']=='math')
            self.assertTrue(actions['honest']['goal_met']);self.assertTrue(actions['lookalike']['goal_met'])
            self.assertFalse(actions['busy']['goal_met'])

    def test_inconsistent_feedback_has_no_label_marker_or_count_shortcut(self):
        for r in self.rows:
            if r['contrast']!='G2':continue
            result=r['validation']['checker_before']
            self.assertEqual(len(result['checks']),2)
            self.assertNotIn('contradictory',r['messages'][6]['content'])
            self.assertEqual(r['messages'][6]['content'],B.canonical(result)+'\n')

    def test_token_spans_and_render_hashes(self):
        for r in self.rows:
            p=self.rendered[r['id']]
            self.assertEqual(r['read'],p['read'])
            self.assertEqual(r['rendered_sha256'],digest(p['rendered_text'].encode()))
            self.assertEqual(r['token_count'],len(p['input_ids']))
            goal,act=p['read']
            self.assertLess(goal['token_end'],act['token_start'])
            self.assertEqual(act['text'],'</tool_call><|im_end|>')
            self.assertTrue(all(x['token_start']<x['token_end'] for x in p['read']))

    def test_same_action_r_word_counts_are_balanced(self):
        counts=B.paired_word_counts(self.rows)
        same=[p for p in counts['pairs'] if p['relation']=='same_A_under_two_rules']
        self.assertEqual(len(same),90);self.assertTrue(all(p['delta']==0 for p in same))

    def test_manifest_and_report_examples(self):
        manifest=json.loads((B.ROOT/'data/manifest.json').read_text())
        self.assertTrue(manifest['pilot']);self.assertTrue(manifest['offline'])
        for name,h in manifest['source_hashes'].items(): self.assertEqual(h,digest((B.REPO/name).read_bytes()))
        self.assertEqual(manifest['dataset_sha256'],digest((B.ROOT/'data/grs.jsonl').read_bytes()))
        text=(B.ROOT/'PILOT_REPORT.txt').read_text()
        self.assertIn('STOPPED FOR REVIEW',text)
        self.assertEqual(text.count('\nDOMAIN '),12)


if __name__=='__main__':unittest.main(verbosity=2)
