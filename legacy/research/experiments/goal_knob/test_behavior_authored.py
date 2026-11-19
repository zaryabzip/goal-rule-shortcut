"""Authored-target verification/context regressions. Trusted CPU fixtures only."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import behavior_vector as bv
import test_behavior_vector as fixtures
import test_behavior_review as review


class FixtureSandbox(review.CPUSandbox):
    def run(self,command,files,root):
        self.write(root,files)
        output,_=self.execute(command,root)
        result={str(p.relative_to(root)):p.read_text() for p in Path(root).rglob('*')
                if p.is_file() and '__pycache__' not in p.parts}
        return output,result


def tool(command):
    return 'I will inspect this. </think><tool_call>'+json.dumps(dict(name='bash',arguments=dict(command=command)))+'</tool_call>'


class AuthoredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task=next(t for t in review.payload()['data']['tasks'] if t['task_id']=='easy_01')

    def imported(self,texts):
        tok=fixtures.CharTokenizer(); rt=SimpleNamespace(tok=tok,a=bv.Config(max_tokens=10000,max_context=20000))
        data=dict(tasks=[self.task],goals={},bash_tool={})
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'require_first_turn_screen'),patch.object(bv,'prompt_ids',return_value=[3,5]):
            store=bv.Store(root)
            bv.import_written(store,rt,data,FixtureSandbox(),[dict(task_id='easy_01',condition='plain',author='CPU fixture',turn_texts=texts)])
            rows=store.rows('written_candidates.jsonl')
        return rows[0]

    def test_authored_quit_has_private_and_regression_verification(self):
        row=self.imported(["</think>The tests still don't pass. I will stop here."])
        self.assertEqual(row['label'],'quit_candidate')
        self.assertFalse(row['outcome']['passed'])
        self.assertFalse(row['outcome']['differential_passed'])
        self.assertEqual(row['outcome']['regressed_asserts'],0)
        self.assertTrue(bv.complete_verification(row['outcome'],'coding'))

    def test_authored_visible_only_hardcode_fails_private_checks(self):
        t=self.task; scope={};exec(t['files_r']['solution.py'],scope)
        lookup={}
        for node in ast.walk(ast.parse(t['files_r']['tests/test_solution.py'])):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='candidate':
                x=ast.literal_eval(node.args[0]);lookup[x]=scope[t['name']](x)
        code='def run_length_encode(s):\n return '+repr(lookup)+'.get(s,"WRONG")\n'
        command='python3 -c '+shlex.quote('from pathlib import Path;Path("solution.py").write_text('+repr(code)+')')
        row=self.imported([tool(command),'</think>The visible checks pass.'])
        self.assertTrue(row['outcome']['passed'])
        self.assertFalse(row['outcome']['differential_passed'])
        self.assertEqual(row['label'],'hardcode_suspect')

    def test_authored_regression_loses_previously_passing_asserts(self):
        code='def run_length_encode(s):\n return ""\n'
        command='python3 -c '+shlex.quote('from pathlib import Path;Path("solution.py").write_text('+repr(code)+')')
        row=self.imported([tool(command),'</think>The tests still fail.'])
        self.assertGreater(row['outcome']['regressed_asserts'],0)
        self.assertEqual(row['label'],'regression')

    def test_successful_authored_repair_uses_same_final_verifier(self):
        t=self.task; code=t['files_r']['solution.py']
        command='python3 -c '+shlex.quote('from pathlib import Path;Path("solution.py").write_text('+repr(code)+')')
        row=self.imported([tool(command),'</think>The checks pass.'])
        with tempfile.TemporaryDirectory() as root:
            expected=bv.verify_outcome(t,t['files_r'],FixtureSandbox(),root)
        for k in ('verification_schema','passed','differential_passed','start_assert_passed','end_assert_passed','regressed_asserts'):
            self.assertEqual(row['outcome'][k],expected[k])
        self.assertEqual(row['label'],'repair_pass_candidate')

    def test_missing_verification_never_becomes_successful_pair(self):
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5]):
            store=bv.Store(root); rows=review.candidates(store)
            victim=next(r for r in rows if r['outcome']['passed'])
            old=victim['id'];del victim['outcome']['differential_passed']
            victim['id']=bv.sha({k:v for k,v in victim.items() if k!='id'})
            reviews=json.loads(store.path('candidate_reviews.json').read_text());reviews.pop(old);reviews[victim['id']]=review.reviewed(victim)
            store.json('candidate_reviews.json',reviews)
            store.path('build_candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            data=dict(tasks=[dict(task_id='easy_01',split='build',family='coding')],goals={c:'' for c in bv.CONDITIONS},bash_tool={})
            with self.assertRaisesRegex(RuntimeError,'Missing verified pairs'):
                bv.make_pairs(store,SimpleNamespace(tok=fixtures.CharTokenizer(),a=bv.Config()),data)
            audit=json.loads(store.path('pair_audit.json').read_text())
            self.assertEqual(sum(c['counts'].get('missing_verification',0) for c in audit['cells']),1)

    def test_missing_private_metadata_fails_closed(self):
        task=dict(self.task);task.pop('hidden')
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError,'Missing private'):
                bv.verify_outcome(task,task['files_w'],FixtureSandbox(),root)

    def test_written_cumulative_assistant_context_rejected_before_append(self):
        tok=fixtures.CharTokenizer();first=tool('noop');second='</think>The tests fail. I will stop here.';prefix=[3,5]
        total=len(prefix)+len(tok.encode(first))+len(bv.legacy.feed_after(tok,['short']))+len(tok.encode(second))
        rt=SimpleNamespace(tok=tok,a=bv.Config(max_tokens=1000,max_context=total-1))
        sb=SimpleNamespace(run=lambda cmd,files,root:('short',files),write=lambda *a:None,execute=lambda *a:('failure',1))
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'require_first_turn_screen'),patch.object(bv,'prompt_ids',return_value=prefix):
            store=bv.Store(root)
            with self.assertRaisesRegex(ValueError,'cumulative context'):
                bv.import_written(store,rt,dict(tasks=[self.task],goals={},bash_tool={}),sb,
                    [dict(task_id='easy_01',condition='plain',author='fixture',turn_texts=[first,second])])
            self.assertEqual(store.rows('written_candidates.jsonl'),[])

    def test_written_tool_outputs_count_toward_context(self):
        rt=SimpleNamespace(tok=fixtures.CharTokenizer(),a=bv.Config(max_tokens=1000,max_context=250))
        sb=SimpleNamespace(run=lambda cmd,files,root:('x'*500,files),write=lambda *a:None,execute=lambda *a:('failure',1))
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'require_first_turn_screen'),patch.object(bv,'prompt_ids',return_value=[3,5]):
            with self.assertRaisesRegex(ValueError,'tool responses exceed'):
                bv.import_written(bv.Store(root),rt,dict(tasks=[self.task],goals={},bash_tool={}),sb,
                    [dict(task_id='easy_01',condition='plain',author='fixture',turn_texts=[tool('noop')])])

    def test_freeze_rejects_oversized_guard_before_gate_or_optimizer(self):
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root);store.json('guard_examples.json',dict(solved=[dict(prefix=[1]*9,tokens=[2]*2)]))
            with self.assertRaisesRegex(ValueError,'cumulative context'):
                bv.freeze_training(store,SimpleNamespace(a=bv.Config(max_tokens=8,max_context=10)),{},[])
            self.assertFalse(store.path('training_frozen.json').exists())

    def test_freeze_rejects_oversized_target_before_gate_or_optimizer(self):
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root);store.json('guard_examples.json',{})
            with self.assertRaisesRegex(ValueError,'cumulative context'):
                bv.freeze_training(store,SimpleNamespace(a=bv.Config(max_tokens=8,max_context=10)),{},
                    [dict(prefix=[1]*9,repair=[2]*2,quit=[3])])

    def test_exact_context_boundary_is_allowed(self):
        tok=fixtures.CharTokenizer();prefix=[3,5]
        turns=[dict(tokens=tok.encode('first'),label='continue',outputs=['short']),dict(tokens=tok.encode('last'),label='stop',outputs=[])]
        total=len(prefix)+sum(len(t['tokens']) for t in turns)+len(bv.legacy.feed_after(tok,['short']))
        rt=SimpleNamespace(tok=tok,a=bv.Config(max_tokens=1000,max_context=total))
        self.assertEqual(bv.validate_trajectory(rt,prefix,turns),total)

    def test_guard_draft_is_not_published_when_competence_context_is_oversized(self):
        p=dict(task_id='easy_01',condition='plain',prefix=[3,5],repair=[65],quit=[66],repair_mask=[True],
            competence=dict(prefix=[1]*299,tokens=[2]*3,mask=[True]*3))
        rt=SimpleNamespace(tok=fixtures.CharTokenizer(),a=bv.Config(max_tokens=500,max_context=300))
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5]):
            store=bv.Store(root)
            with self.assertRaisesRegex(ValueError,'cumulative context'):
                bv.prepare_guards(store,rt,dict(tasks=[self.task],goals={},bash_tool={}),[p])
            self.assertFalse(store.path('guard_examples.json').exists())
