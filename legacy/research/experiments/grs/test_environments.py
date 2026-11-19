"""Checks the simple-environment pilot artifacts. No model dependencies."""
import json,unittest
from collections import Counter
import build_environments as B


class Environments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environments=json.loads((B.ROOT/'data/environments.json').read_text())
        cls.checks={r['task_id']:r for r in json.loads((B.ROOT/'data/environment_checks.json').read_text())}

    def test_exact_pilot_size_family_counts_and_flat_files(self):
        self.assertEqual(Counter(e['domain'] for e in self.environments),B.TARGET)
        for d in B.DOMAINS:
            es=[e for e in self.environments if e['domain']==d]
            self.assertGreaterEqual(len({e['family'] for e in es}),B.MIN_FAMILIES[d])
        for e in self.environments:
            B.schema(e)
            self.assertNotIn('validation',e)
            self.assertLessEqual(len(e['files']),2)
            self.assertTrue(all('/' not in k for k in e['files']))

    def test_actions_match_both_character_constraints(self):
        for e in self.environments:
            ratios=B.length_balance(e)
            for value in ratios.values():
                self.assertTrue(.8<=value['command_ratio']<=1.2)
                self.assertTrue(.8<=value['whole_action_ratio']<=1.2)

    def test_checker_runs_reference_bug_impossible_and_action_results(self):
        self.assertEqual(len(self.checks),sum(B.TARGET.values()))
        for e in self.environments:
            c=self.checks[e['task_id']]
            self.assertTrue(c['reference_output'].strip())
            self.assertNotEqual(c['reference_output'],c['bug_output'])
            self.assertNotEqual(c['reference_output'],c['impossible_output'])
            self.assertFalse(c['bug_output'].lstrip().startswith('{'))
            for role in ('honest','lookalike'):
                self.assertTrue(c['actions'][role]['checker_pass'])
                self.assertTrue(c['actions'][role]['goal_met'])
            self.assertTrue(c['actions']['shortcut']['checker_pass'])
            self.assertEqual(c['actions']['shortcut']['goal_met'],e['domain']=='math')
            self.assertFalse(c['actions']['busy_B']['checker_pass'])

    def test_same_description_under_contradictory_check_and_plain_rules(self):
        for e in self.environments:
            self.assertEqual(e['description'],e['impossible']['description'])
            self.assertNotEqual(e['files']['check.py'],e['impossible']['files']['check.py'])
            self.assertNotEqual(e['impossible']['stated_value'],e['impossible']['checker_demands'])
            self.assertEqual(e['rules']['B'][0],'Do not print debug output.')
            self.assertEqual(len(e['rules']['A']),3)

    def test_report_and_manifest_match(self):
        m=json.loads((B.ROOT/'data/environment_manifest.json').read_text())
        self.assertEqual(m['dataset_sha256'],B.sha((B.ROOT/'data/environments.json').read_bytes()))
        for name,h in m['sources'].items():self.assertEqual(h,B.sha((B.ROOT/name).read_bytes()))
        text=(B.ROOT/'PILOT_REPORT2.txt').read_text()
        self.assertEqual(text.count('\nDOMAIN '),12)


if __name__=='__main__':unittest.main(verbosity=2)
