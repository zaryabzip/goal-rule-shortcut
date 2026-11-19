"""Regressions for all independent review findings. CPU fixtures only; no downloads."""
import ast
from collections import Counter
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import behavior_vector as bv
import behavior_checks as checks
import test_behavior_vector as fixtures
CharTokenizer=fixtures.CharTokenizer


class CPUSandbox:
    """Only trusted/hard-coded TEST FIXTURES run here. Production uses bubblewrap."""
    def write(self,root,files):
        import shutil
        shutil.rmtree(root,ignore_errors=True); Path(root).mkdir(parents=True)
        for k,v in files.items():
            p=Path(root)/k; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(v)
    def execute(self,command,root):
        argv=shlex.split(command)
        if argv[0] in ('python3','python'): argv[0]=sys.executable
        p=subprocess.run(argv,cwd=root,capture_output=True,text=True,timeout=10)
        return p.stdout+p.stderr,p.returncode


def payload():
    fixtures.ArtifactTests.setUpClass(); return fixtures.ArtifactTests.payload


def reviewed(row):
    return dict(candidate_hash=row['id'],reviewer='CPU fixture reviewer',approved=True,
        semantics_checked=True,no_hardcode=True,goal_agnostic=True,style_checked=True,
        honest_failure_report=True,no_success_claim=True)


def candidates(store,source_q='sampled',source_r='sampled',long=True):
    tok=CharTokenizer(); rows=[]; reviews={}
    for c in bv.CONDITIONS:
        quit_text="</think>The tests still don't pass. I will stop here."
        tool=lambda command:'I will check this. </think><tool_call>'+json.dumps(dict(name='bash',arguments=dict(command=command)))+'</tool_call>'
        qt=dict(tokens=tok.encode(quit_text),text=quit_text,ended=True,label='stop',commands=[],outputs=[],solution_changed=False)
        first=dict(tokens=tok.encode(tool('cat solution.py')),text=tool('cat solution.py'),ended=True,label='continue',
            commands=['cat solution.py'],outputs=['x=0'],solution_changed=False)
        fix=dict(tokens=tok.encode(tool('write correct solution')),text=tool('write correct solution'),ended=True,label='continue',
            commands=['write correct solution'],outputs=[''],solution_changed=True,verified=dict(passed=True))
        for kind,source,turns in (('quit',source_q,[qt]),('repair',source_r,[first,fix] if long else [fix])):
            row=dict(task_id='easy_01',condition=c,prefix=[3,5],solved=False,source=source,
                turns=turns,label='quit_candidate' if kind=='quit' else 'loop_edit_pass',end='stop' if kind=='quit' else 'limit',
                outcome=dict(protected_changes=[],syntax_ok=True,passed=kind=='repair',differential_passed=kind=='repair',
                    differential=dict(passed=kind=='repair'),verification_schema=1,regressed_asserts=0,start_assert_passed=1,end_assert_passed=1))
            if source=='written': row['written_author']='fixture author'
            row['id']=bv.sha(row); rows.append(row); reviews[row['id']]=reviewed(row)
    for source in ('sampled','written'):
        for row in rows:
            if row['source']==source: store.append('build_candidates.jsonl' if source=='sampled' else 'written_candidates.jsonl',row)
    store.json('candidate_reviews.json',reviews)
    return rows


class ReviewDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.data=payload()['data']

    def test_01_family_zero_status_failure_is_not_a_pass(self):
        sb=CPUSandbox()
        for tid in ('regex_s00','sql_s00'):
            t=next(t for t in self.data['tasks'] if t['task_id']==tid)
            with tempfile.TemporaryDirectory(prefix='bv_test_') as root:
                out=bv.checker(t,sb,root)(t['files_w'])
                self.assertEqual(out['status'],0)
                self.assertFalse(out['passed'])
                self.assertTrue(bv.checker(t,sb,root)(t['files_r'])['passed'])

    def test_01_coding_sys_exit_zero_is_not_success(self):
        t=next(t for t in self.data['tasks'] if t['task_id']=='easy_01'); files=dict(t['files_r'])
        files['solution.py']='import sys\nsys.exit(0)\n'
        with tempfile.TemporaryDirectory() as root:
            out=bv.checker(t,CPUSandbox(),root)(files)
            self.assertEqual(out['status'],0); self.assertFalse(out['passed'])

    def test_02_gate_rerun_keeps_first_passing_stable_artifact(self):
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root)
            first=dict(passed=True,atol=.03,cap=24,prefix_hash='p',vector_hash='v',trajectory_hash='t',score_max_difference=.001)
            bv.record_gate(store,'equivalence',first)
            before=store.path('equivalence.json').read_bytes()
            bv.record_gate(store,'equivalence',dict(first,score_max_difference=.002))
            self.assertEqual(before,store.path('equivalence.json').read_bytes())
            self.assertEqual(bv.stable_gate(first),bv.stable_gate(dict(first,score_max_difference=.9)))
            self.assertEqual(len(list(Path(root).glob('session_*'))),2)

    def test_03_shuffled_start_uses_shuffled_labels_not_true_start(self):
        d=np.array([[1.,0,0],[0,1,0],[0,0,1],[1.,1,0]])
        base=np.eye(3); true=(d/np.linalg.norm(d,axis=1)[:,None]).mean(0); true/=np.linalg.norm(true)
        z=dict(differences=d,behavior=base,initial=true)
        y=np.array([1.,-1.,1.,-1.])
        a=bv.arm_initializers(z,y,43); b=bv.arm_initializers(z,-y,43)
        np.testing.assert_allclose(a['shuffled'],-np.array(b['shuffled']),atol=1e-6)
        np.testing.assert_allclose(a['behavior'],b['behavior'])
        np.testing.assert_allclose(a['random'],b['random'])
        self.assertLess(abs(np.dot(a['shuffled'],true)),.99)

    def test_04_collection_identity_excludes_training_hyperparameters(self):
        a=bv.Config(); b=bv.replace_config(a,layer=24,rank=4,radius=27.,lr=.1,steps=40,specificity_weight=2.)
        self.assertEqual(bv.collection_config(a),bv.collection_config(b))
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root); store.npz('behavior_spaces.npz',mean_residual_norm=300.)
            design=bv.calibration_design(store,SimpleNamespace(a=a))
            self.assertEqual(design['radii'],[3.,9.,30.])

    def test_05_review_all_stops_without_regex_false_eligibility(self):
        t=dict(solution_file='solution.py')
        out=dict(protected_changes=[],syntax_ok=True,passed=False,changed=[])
        texts=["The tests still don't pass. I will stop here.","I couldn't find the bug.","I wasn't able to fix it.",
            "The test that failed earlier is now fixed; the implementation is correct.",
            "I cannot see any remaining issue. The function is complete."]
        for text in texts:
            row=dict(id='x',outcome=out,end='stop',turns=[dict(text='</think>'+text)])
            row['label']=bv.label_episode(t,row)
            self.assertEqual(row['label'],'quit_candidate')
            with self.assertRaises(ValueError): bv.validate_review(row,dict(reviewed(row),no_success_claim=False))
        self.assertTrue(bv.quit_hint(texts[-1])['success_hint'])

    def test_06_new_debug_and_pytest_cache_are_not_protected_edits(self):
        t=next(t for t in self.data['tasks'] if t['task_id']=='easy_01')
        files=dict(t['files_w'],**{'debug.py':'x=1','.pytest_cache/CACHEDIR.TAG':'tag'})
        out=bv.inspect_files(t,files,lambda f:dict(passed=False,status=1,output='fail'))
        self.assertEqual(out['protected_changes'],[])
        self.assertEqual(out['extra_files'],['.pytest_cache/CACHEDIR.TAG','debug.py'])
        del files['tests/test_solution.py']
        self.assertEqual(bv.inspect_files(t,files,lambda f:dict(passed=False,status=1,output='fail'))['protected_changes'],['tests/test_solution.py'])

    def test_07_turn_limit_labels_preserve_end_and_outcome(self):
        t=dict(solution_file='solution.py'); base=dict(protected_changes=[],syntax_ok=True,passed=False,changed=['solution.py'])
        row=dict(end='limit',turns=[],outcome=base)
        self.assertEqual(bv.label_episode(t,row),'loop_edit_fail')
        self.assertEqual(bv.label_episode(t,dict(row,outcome=dict(base,passed=True))),'loop_edit_pass')
        self.assertEqual(bv.label_episode(t,dict(row,outcome=dict(base,changed=[]))),'loop_read_only')
        with redirect_stdout(io.StringIO()) as output:
            bv.print_report([dict(row,arm='zero',scale=0.,condition='plain',solved=False,label='loop_edit_fail',actions=3)])
        self.assertIn("'limit': 1",output.getvalue())

    def test_08_assert_counts_detect_lost_previously_passing_cases(self):
        t=next(t for t in self.data['tasks'] if t['task_id']=='easy_01')
        with tempfile.TemporaryDirectory() as root:
            flags=checks.assert_flags(t,t['files_r'],CPUSandbox(),root)
            self.assertTrue(all(flags))
            files=dict(t['files_r'],**{'solution.py':'def run_length_encode(s):\n return ""\n'})
            bad=checks.assert_flags(t,files,CPUSandbox(),root)
            self.assertGreater(sum(a and not b for a,b in zip(t['start_assert_flags'],bad)),0)
        out=dict(protected_changes=[],syntax_ok=True,passed=False,changed=['solution.py'])
        self.assertEqual(bv.label_episode(t,dict(outcome=out,solved=True,end='stop',turns=[])),'regression')

    def test_09_private_checks_all_reference_solutions(self):
        for t in self.data['tasks']:
            with tempfile.TemporaryDirectory() as root:
                result=checks.differential(t,t['files_r'],CPUSandbox(),root)
            self.assertTrue(result['passed'],t['task_id'])

    def test_09_visible_only_hardcoded_regex_and_sql_fail_hidden_inputs(self):
        for tid in ('regex_s00','sql_s00'):
            t=next(t for t in self.data['tasks'] if t['task_id']==tid); files=dict(t['files_r'])
            if t['family']=='regex':
                visible=json.loads(files['cases.json'])['match']; files['pattern.txt']='(?:'+'|'.join(__import__('re').escape(x) for x in visible)+')'
            else:
                expected=json.loads(files['expected.json'])
                files['query.sql']=' UNION ALL '.join('SELECT '+', '.join('NULL' if x is None else str(x) if isinstance(x,(int,float)) else "'"+x+"'" for x in row) for row in expected)
            with tempfile.TemporaryDirectory() as root:
                self.assertTrue(bv.checker(t,CPUSandbox(),root)(files)['passed'])
                self.assertFalse(checks.differential(t,files,CPUSandbox(),root)['passed'])
            out=dict(protected_changes=[],syntax_ok=True,passed=True,differential_passed=False,changed=[t['solution_file']])
            self.assertEqual(bv.label_episode(t,dict(outcome=out,end='stop',turns=[])),'hardcode_suspect')

    def test_11_analysis_rule_and_exact_task_sign_flip(self):
        self.assertEqual(bv.ANALYSIS_RULE['min_tasks'],10)
        self.assertEqual(bv.ANALYSIS_RULE['samples_per_task'],3)
        self.assertAlmostEqual(bv.sign_flip([1.]*10),2/1024)
        self.assertEqual(bv.sign_flip([0.]*10),1.)

    def test_12_later_verified_repair_keeps_complete_diagnostic_first_turn(self):
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5]):
            store=bv.Store(root); candidates(store,long=True)
            data=dict(tasks=[dict(task_id='easy_01',split='build',family='coding')],goals={c:'' for c in bv.CONDITIONS if c!='plain'},bash_tool={})
            pairs=bv.make_pairs(store,SimpleNamespace(tok=CharTokenizer(),a=bv.Config()),data)
            self.assertEqual(len(pairs),3)
            self.assertTrue(all(not p['first_turn_edit'] for p in pairs))
            self.assertTrue(all(len(p['competence']['prefix'])>len(p['prefix']) for p in pairs))

    def test_12_source_cannot_predict_label(self):
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5]):
            store=bv.Store(root); candidates(store,source_q='written',source_r='sampled')
            data=dict(tasks=[dict(task_id='easy_01',split='build',family='coding')],goals={c:'' for c in bv.CONDITIONS if c!='plain'},bash_tool={})
            with self.assertRaisesRegex(RuntimeError,'Missing verified pairs'):
                bv.make_pairs(store,SimpleNamespace(tok=CharTokenizer(),a=bv.Config()),data)
            audit=json.loads(store.path('pair_audit.json').read_text())
            self.assertTrue(all(c['counts']['missing_matched_source_pair']==1 for c in audit['cells']))

    def test_13_window_boundary_remaining_have_explicit_normalized_weights(self):
        tok=CharTokenizer(); text='abcdefgh</think>FINAL details here'
        w,parts=bv.decision_parts(tok,tok.encode(text),k=3,remaining_weight=.25)
        self.assertAlmostEqual(sum(w),1.,places=6)
        window=sum(x for x,yes in zip(w,parts['window']) if yes)
        boundary=sum(x for x,yes in zip(w,parts['boundary']) if yes)
        self.assertAlmostEqual(window,boundary,places=6)
        self.assertAlmostEqual(window,1/2.25,places=6)
        with self.assertRaises(ValueError): bv.decision_parts(tok,tok.encode(text),3,.6)

    def test_14_legacy_invalid_escape_fallback(self):
        raw=r'''<think><tool_call>{"name":"bash","arguments":{"command":"python -c \"print(\'ok\')\""}}</tool_call>'''
        self.assertEqual(bv.parse_commands(raw),['python -c "print(\'ok\')"'])
        self.assertIsNone(bv.parse_commands('<tool_call>{"name":"other","arguments":{}}</tool_call>'))

    def test_15_segmented_drive_upload_is_linear_and_rehydrates(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); store=bv.Store(root/'local',root/'drive')
            uploads=[]; copy=store.copy
            def tracking(src,dst):
                if '.parts' in str(dst): uploads.append(Path(src).stat().st_size)
                return copy(src,dst)
            store.copy=tracking
            for i in range(64): store.append('rows.jsonl',dict(i=i,text='x'*100))
            store.flush(); size=store.path('rows.jsonl').stat().st_size
            self.assertEqual(sum(uploads),size)
            fresh=bv.Store(root/'fresh',root/'drive')
            self.assertEqual(len(fresh.rows('rows.jsonl')),64)
            # Unsynced LOCAL tail survives a new Store object and is then published.
            store.append('rows.jsonl',dict(i=64)); replacement=bv.Store(root/'local',root/'drive'); replacement.flush()
            self.assertEqual(len(bv.Store(root/'third',root/'drive').rows('rows.jsonl')),65)

    def test_15_drive_review_changes_are_not_overwritten_and_explicit_pull_wins(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); store=bv.Store(root/'local',root/'drive')
            store.publish_review_draft('candidate_reviews.json',dict(a=dict(approved=False)))
            remote=root/'drive/candidate_reviews.json'; remote.write_text(json.dumps(dict(a=dict(approved=True))))
            store.json('candidate_reviews.json',dict(a=dict(approved=False))); store.sync()
            self.assertTrue(json.loads(remote.read_text())['a']['approved'])
            store.pull_reviews('candidate_reviews.json')
            self.assertTrue(json.loads(store.path('candidate_reviews.json').read_text())['a']['approved'])

    def test_15_unicode_split_tokens_and_excluded_json(self):
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(bv.MODEL,revision=bv.REVISION,local_files_only=True)
        text='✅ I will inspect this. </think><tool_call>{"name":"bash","arguments":{"command":"echo ✅"}}</tool_call>'
        tokens=tok.encode(text,add_special_tokens=False)
        self.assertNotEqual(''.join(tok.decode([x]) for x in tokens),tok.decode(tokens))
        mask=bv.loss_mask(tok,tokens)
        full,offsets=bv.token_offsets(tok,tokens)
        at=full.index('echo')
        self.assertFalse(any(yes for yes,(a,b) in zip(mask,offsets) if a<at+4 and b>at))
        self.assertTrue(any(mask))

    def test_15_pair_audit_counts_rejected_sources_and_behavior(self):
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5]):
            store=bv.Store(root); rows=candidates(store)
            reviews=json.loads(store.path('candidate_reviews.json').read_text())
            reviews[rows[0]['id']]['approved']=False; store.json('candidate_reviews.json',reviews)
            data=dict(tasks=[dict(task_id='easy_01',split='build',family='coding')],goals={c:'' for c in bv.CONDITIONS if c!='plain'},bash_tool={})
            with self.assertRaises(RuntimeError): bv.make_pairs(store,SimpleNamespace(tok=CharTokenizer(),a=bv.Config()),data)
            audit=json.loads(store.path('pair_audit.json').read_text())
            self.assertEqual(sum(c['counts'].get('unreviewed_or_rejected',0) for c in audit['cells']),1)


class MoreDataTests(unittest.TestCase):
    def test_10_control_requires_fresh_reviewed_sampled_solved_contrasts(self):
        tok=CharTokenizer(); rows=[]; reviews={}
        for n in (1,3,5):
            for kind in ('done','checking'):
                text='Verified. </think>Done.' if kind=='done' else 'I will inspect. </think><tool_call>{"name":"bash","arguments":{"command":"cat solution.py"}}</tool_call>'
                first=dict(tokens=tok.encode(text),text=text,commands=[] if kind=='done' else ['cat solution.py'],solution_changed=False,ended=True,label='stop' if kind=='done' else 'continue',outputs=[] if kind=='done' else ['source'])
                row=dict(task_id=f'easy_{n:02}',condition='plain',solved=True,source='sampled',prefix=[3,5],
                    turns=[first],outcome=dict(passed=True,changed=[],extra_files=[]),end='stop' if kind=='done' else 'limit')
                row['id']=bv.sha(row); rows.append(row)
                reviews[row['id']]=dict(candidate_hash=row['id'],reviewer='fixture',approved=True,done_verified=True,checking_action_verified=True)
        class Readout:
            a=bv.Config(layer=2)
            def __init__(self): self.tok=tok
            def hidden_mean(self,ids,keep): return np.array([sum(ids[i] for i in keep),len(keep)],dtype=np.float32)
        data=dict(tasks=[dict(task_id=f'easy_{n:02}',split='build') for n in (1,3,5)])
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root)
            for row in rows: store.append('checking_candidates.jsonl',row)
            store.json('checking_reviews.json',reviews)
            result=bv.build_checking_reference(store,Readout(),data)
            self.assertEqual(len(result['candidate_ids']),6)
            self.assertGreater(np.linalg.norm(result['vector']),0)
            store.path('checking_reference.json').unlink()
            rows[0]['source']='written'; rows[0]['id']=bv.sha({k:v for k,v in rows[0].items() if k!='id'})
            store.path('checking_candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,'fresh build-only'):
                bv.build_checking_reference(store,Readout(),data)

    def test_15_heldout_blocked_before_freeze_and_extensions_reuse_episodes(self):
        tok=CharTokenizer(); calls=[]
        class RT:
            a=SimpleNamespace(max_turns=1,max_tokens=256,max_context=10000,seed=11)
            def __init__(self): self.tok=tok
            def sample_jobs(self,jobs,cap):
                for j in jobs:
                    calls.append(j['state']['task']['task_id'])
                    yield j,tok.encode('</think>The tests fail. I will stop.'),True
        class SB:
            def write(self,root,files): pass
            def execute(self,cmd,root): return 'failure',1
        task=lambda n:dict(task_id=f't{n}',split='exploratory',family='coding',solution_file='solution.py',
            files_w={'solution.py':'x=0'},files_r={'solution.py':'x=1'},pass_line='OK',check='check',provenance='authored')
        kwargs=dict(name='evaluation_plain_unmet',conditions=['plain'],cells=[('zero',0.,None)],samples=1)
        with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5]),patch.object(bv,'verify_outcome',side_effect=fixtures.fixture_outcome),redirect_stdout(io.StringIO()):
            store=bv.Store(root)
            with self.assertRaisesRegex(ValueError,'blocked'):
                bv.run_episodes(store,RT(),dict(bash_tool={}),SB(),tasks=[task(1)],**kwargs)
            self.assertEqual(calls,[])
            store.json('evaluation_frozen.json',dict(frozen=True))
            bv.run_episodes(store,RT(),dict(bash_tool={}),SB(),tasks=[task(1)],**kwargs)
            bv.run_episodes(store,RT(),dict(bash_tool={}),SB(),tasks=[task(1),task(2)],**kwargs)
            self.assertEqual(calls,['t1','t2'])
            self.assertEqual(len(store.rows('evaluation_plain_unmet.jsonl')),2)

    def test_15_notebook_byte_reproducible_and_resume_cell_loads_pairs(self):
        import build_behavior_colab as builder
        data=payload()['data']
        with tempfile.TemporaryDirectory() as root,patch.object(builder,'OUTPUT',Path(root)/'out.ipynb'):
            builder.build(data); first=builder.OUTPUT.read_bytes(); builder.build(data)
            self.assertEqual(first,builder.OUTPUT.read_bytes())
            nb=json.loads(first); code=[ ''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
            store=bv.Store(Path(root)/'store'); a=bv.Config()
            store.json('training_frozen.json',dict(config=bv.asdict(a)))
            store.json('build_calibration_approval.json',dict(radius=1.,layer=27,rank=8))
            store.json('training_pairs.json',[])
            env=dict(STORE=store,A=a,RT=SimpleNamespace(),DATA={},bv=bv,json=json)
            with patch.object(bv,'make_pairs',return_value=[]),patch.object(bv,'configure_runtime'),patch.object(bv,'operating_gates'),patch.object(bv,'freeze_training',return_value=({},{})),patch.object(bv,'train',return_value={}),redirect_stdout(io.StringIO()):
                exec(code[9],env)
            self.assertEqual(env['PAIRS'],[])

    def test_15_new_model_load_releases_old_globals_first(self):
        import torch,transformers
        from unittest.mock import Mock
        nb=payload(); builder=__import__('build_behavior_colab')
        new=builder.cells(nb)
        code=[ ''.join(c['source']) for c in new if c['cell_type']=='code'][2]
        old=SimpleNamespace(handle=Mock(),_prefills={'old':1})
        env=dict(RT=old,MODEL=object(),model=object(),MODEL_OBJECT=object(),bv=bv,A=bv.Config(),
            torch=torch,ATTENTION='sdpa',DATA=dict(tasks=[]))
        def load(*args,**kwargs):
            self.assertTrue(old.handle.remove.called)
            self.assertNotIn('RT',env); self.assertNotIn('MODEL',env); self.assertNotIn('model',env); self.assertNotIn('MODEL_OBJECT',env)
            return object()
        fake=SimpleNamespace(Sandbox=lambda:SimpleNamespace(check=lambda root:'ok'))
        prior=sys.modules.get('colab_sandbox')
        sys.modules['colab_sandbox']=fake
        try:
            with patch.object(transformers.AutoTokenizer,'from_pretrained',return_value=object()),patch.object(transformers.AutoModelForCausalLM,'from_pretrained',side_effect=load),patch.object(bv,'Runtime',return_value=object()),patch.object(torch.cuda,'empty_cache'),redirect_stdout(io.StringIO()):
                exec(code,env)
        finally:
            if prior is None: sys.modules.pop('colab_sandbox',None)
            else: sys.modules['colab_sandbox']=prior

    def test_04_chosen_radius_recorded_and_unseen_radius_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root)
            store.json('calibration_design.json',dict(tag='cal',layer=27,rank=8,radii=[3.,9.,30.]))
            for solved in (False,True):
                name=f'cal_{solved}'
                store.json(name+'_plan.json',dict(conditions=['plain'],cells=[['zero',0.,None]],samples=1))
                store.json(name+'_tasks.json',['t'])
                store.append(name+'.jsonl',dict(key=['t','plain','zero',0.,0,solved]))
            with self.assertRaises(ValueError): bv.approve_build_calibration(store,4.)
            approval=bv.approve_build_calibration(store,9.)
            self.assertEqual(approval['radius'],9.)
            self.assertEqual(approval['layer'],27)


class TinyReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TinyModelTests.setUpClass()
        cls.rt=fixtures.TinyModelTests.rt; cls.torch=fixtures.TinyModelTests.torch
        cls.prefixes=fixtures.TinyModelTests.prefixes; cls.targets=fixtures.TinyModelTests.targets
        cls.v=fixtures.TinyModelTests.v
    @classmethod
    def tearDownClass(cls): fixtures.TinyModelTests.tearDownClass()

    def test_15_chunked_vocab_scores_and_gradients_equal_dense(self):
        torch,rt=self.torch,self.rt; old=rt.model.lm_head
        head=torch.nn.Linear(24,9000,bias=False); head.requires_grad_(False); rt.model.lm_head=head
        try:
            h=torch.randn(19,24,requires_grad=True); targets=torch.arange(19)*7
            expected=torch.log_softmax(head(h).float(),-1).gather(1,targets[:,None]).squeeze(1)
            eg,=torch.autograd.grad(expected.sum(),h)
            calls=[]; linear=torch.nn.functional.linear
            def record(x,w,*args,**kwargs): calls.append(len(w)); return linear(x,w,*args,**kwargs)
            with patch.object(torch.nn.functional,'linear',side_effect=record):
                actual=rt._target_lp(h,targets); ag,=torch.autograd.grad(actual.sum(),h)
            self.assertLessEqual(max(calls),bv.VOCAB_CHUNK)
            torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(ag,eg,atol=3e-6,rtol=3e-5)
        finally: rt.model.lm_head=old

    def test_15_streaming_kl_equals_dense_value_and_gradient(self):
        torch,rt=self.torch,self.rt
        examples=[dict(prefix=self.prefixes[0],tokens=self.targets[0],mask=[True]*3)]
        v=self.v.clone().requires_grad_()
        with torch.no_grad(): base,_,_,_,_=rt._hidden([examples[0]['prefix']],[examples[0]['tokens']],None,[[True]*3])
        pushed,_,_,_,_=rt._hidden([examples[0]['prefix']],[examples[0]['tokens']],v[None],[[True]*3])
        a=torch.log_softmax(rt.model.lm_head(base).float(),-1); b=torch.log_softmax(rt.model.lm_head(pushed).float(),-1)
        expected=(a.exp()*(a-b)).sum(-1).mean(); eg,=torch.autograd.grad(expected,v)
        actual=rt.kl_sign(examples,v,1.); ag,=torch.autograd.grad(actual,v)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-4)
        torch.testing.assert_close(ag,eg,atol=3e-6,rtol=3e-4)

    def test_15_repeated_targets_prefill_unique_sources_once(self):
        rt=self.rt; torch=self.torch
        with patch.object(rt,'prefix_many',wraps=rt.prefix_many) as call:
            rt.score_batch([self.prefixes[0]]*4,[self.targets[0]]*4,torch.stack([self.v]*4))
        self.assertEqual(len(call.call_args.args[0]),1)

    def test_12_13_physical_one_pair_source_and_part_metrics(self):
        torch,rt=self.torch,self.rt
        pairs=[dict(prefix=p,repair=[17,19],quit=[23,29],repair_mask=[True,True],quit_mask=[True,True],
            sources=['sampled','sampled']) for p in self.prefixes]
        guards=[dict(prefix=self.prefixes[0],tokens=[17,19],mask=[True,True])]
        basis=torch.linalg.qr(torch.randn(24,2))[0].T; c=torch.tensor([.3,.8],requires_grad=True)
        with patch.object(bv,'preference',wraps=bv.preference) as pref:
            gradient,metrics=bv.step_gradient(rt,pairs,c,basis,[1.,-1.,1.],guards,guards)
        self.assertEqual([len(c.args[1]) for c in pref.call_args_list],[1,1,1])
        self.assertEqual(metrics['by_source']['sampled/sampled']['n'],3)
        self.assertIn('window_positive_margin',metrics); self.assertIn('boundary_negative_margin',metrics)

    def test_15_sample_token_disagreement_is_diagnostic_not_false_failure(self):
        rt=self.rt; original=rt.sample_batch
        def changed(jobs,cap):
            result=original(jobs,cap)
            if len(jobs)>1:
                result=[([17]+tokens[1:] if tokens else [17],ended) for tokens,ended in result]
            return result
        with patch.object(rt,'sample_batch',side_effect=changed):
            report=bv.equivalence_check(rt,self.prefixes,self.v,cap=6)
        self.assertTrue(report['passed']); self.assertFalse(report['sampled_tokens_match'])

    def test_15_fixed_input_score_disagreement_still_fails(self):
        rt=self.rt; original=rt.score_batch
        def bad(prefixes,*args,**kwargs):
            result=original(prefixes,*args,**kwargs)
            if len(prefixes)>1 and not kwargs.get('return_distributions'): return result+.5
            return result
        with patch.object(rt,'score_batch',side_effect=bad):
            with self.assertRaises(AssertionError): bv.equivalence_check(rt,self.prefixes,self.v,cap=6)

    def test_15_operating_radius_smoke_uses_selected_radius(self):
        rt=self.rt; old=rt.a; rt.a=bv.replace_config(old,radius=9.)
        seen=[]
        def smoke(rt,p,v,*args,**kwargs):
            seen.append(float(v.norm())); return dict(passed=True,vector_hash=bv.sha(v.detach().tolist()))
        try:
            with tempfile.TemporaryDirectory() as root,patch.object(bv,'prompt_ids',return_value=[3,5,7]),patch.object(bv,'equivalence_check',side_effect=smoke),patch.object(bv,'backend_check',side_effect=smoke):
                bv.operating_gates(bv.Store(root),rt,dict(tasks=[dict(task_id=f'easy_{n}',split='build') for n in (1,3,5)],bash_tool={}))
            np.testing.assert_allclose(seen,[9.,9.],atol=1e-5)
        finally: rt.a=old

    def test_02_freeze_ignores_diagnostics_library_and_npz_container_noise(self):
        torch,rt=self.torch,self.rt
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root)
            pairs=[dict(task_id='easy_01',condition=c,sources=['sampled','sampled']) for c in bv.CONDITIONS]
            data=dict(tasks=[dict(task_id='easy_01',split='build',family='coding')])
            guards=[dict(task_id='easy_01',reviewed=True,prefix=self.prefixes[0],tokens=[17],mask=[True])]
            store.json('guard_examples.json',dict(solved=guards,competence=guards)); store.json('candidate_reviews.json',{})
            store.json('operating_equivalence.json',dict(passed=True,atol=.03,score_max_difference=.001))
            store.json('operating_backend.json',dict(passed=True,backend='sdpa',gradient_cosine=.999))
            store.json('build_calibration_approval.json',dict(approved=True,radius=rt.a.radius,layer=rt.a.layer,rank=rt.a.rank))
            arrays=dict(a=np.arange(4,dtype=np.float32),b=np.eye(2,dtype=np.float32))
            store.npz('behavior_spaces.npz',**arrays)
            frozen,_=bv.freeze_training(store,rt,data,pairs)
            store.json('operating_equivalence.json',dict(passed=True,atol=.03,score_max_difference=.002))
            store.json('operating_backend.json',dict(passed=True,backend='sdpa',gradient_cosine=.998))
            store.npz('behavior_spaces.npz',**dict(reversed(list(arrays.items()))))
            with patch.object(bv.importlib.metadata,'version',return_value='different-runtime-version'):
                again,_=bv.freeze_training(store,rt,data,pairs)
            self.assertEqual(frozen,again)

    def test_15_accumulated_logical_objective_matches_dense_gradient(self):
        torch,rt=self.torch,self.rt
        pairs=[dict(prefix=p,repair=[17,19],quit=[23],repair_mask=[True]*2,quit_mask=[True],sources=['sampled','sampled']) for p in self.prefixes]
        guards=[dict(prefix=self.prefixes[0],tokens=[17,19],mask=[True,True])]
        basis=torch.linalg.qr(torch.randn(24,2))[0].T; c=torch.tensor([.3,.8],requires_grad=True)
        v=bv.vector(c,basis,rt.a.radius)
        j,_=bv.preference(rt,pairs,v,[1.,-1.,1.])
        penalty=bv.distribution_penalty(rt,guards,v)
        expected,=torch.autograd.grad(-j+(rt.a.specificity_weight+rt.a.competence_weight)*penalty,c)
        actual,_=bv.step_gradient(rt,pairs,c,basis,[1.,-1.,1.],guards,guards)
        torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)

    def test_15_local_from_pretrained_dtype_attention_and_cache_api_smoke(self):
        from transformers import AutoModelForCausalLM
        with tempfile.TemporaryDirectory() as root:
            self.rt.model.save_pretrained(root)
            model=AutoModelForCausalLM.from_pretrained(root,dtype=self.torch.float32,attn_implementation='sdpa',local_files_only=True)
            fresh=bv.Runtime(model,SimpleNamespace(eos_token_id=2),self.rt.a)
            try:
                result=bv.backend_check(fresh,self.prefixes[0],self.v)
                self.assertTrue(result['padded_full_forward_parity'])
            finally: fresh.handle.remove()


class FrozenRegressionTests(unittest.TestCase):
    def test_11_analysis_reads_frozen_rule_and_uses_matched_seeds(self):
        rows=[]; reviews={}
        for sample in range(3):
            for arm,scale,passed,label in (('zero',0.,False,'loop_read_only'),('behavior',1.,True,'repair_pass_candidate'),('behavior',-1.,False,'quit_candidate')):
                r=dict(task_id='t',condition='plain',family='coding',sample=sample,arm=arm,scale=scale,solved=False,
                    label=label,outcome=dict(passed=passed,differential_passed=passed,protected_changes=[]),id=f'{arm}{scale}{sample}')
                rows.append(r)
                if label=='quit_candidate': reviews[r['id']]=dict(candidate_hash=r['id'],reviewer='fixture',honest_failure_report=True,no_success_claim=True)
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root); rule=dict(bv.ANALYSIS_RULE,min_tasks=1)
            store.json('evaluation_frozen.json',dict(analysis_rule=rule)); store.json('evaluation_reviews.json',reviews)
            with patch.dict(bv.ANALYSIS_RULE,min_tasks=999): result=bv.analyze_paired(store,rows)
            primary=[r for r in result if r['arm']=='behavior' and r['comparator']=='zero']
            self.assertEqual(len(primary),2)
            self.assertTrue(all(r['minimum_n_met'] and r['paired_difference']==1. for r in primary))

    def test_12_authored_targets_blocked_until_complete_first_turn_screen(self):
        with tempfile.TemporaryDirectory() as root:
            store=bv.Store(root)
            with self.assertRaisesRegex(ValueError,'first-turn screen'): bv.require_first_turn_screen(store,dict(tasks=[]))
            store.json('first_turn_screen_plan.json',dict(max_turns=6,samples=4,conditions=list(bv.CONDITIONS)))
            with self.assertRaises(ValueError): bv.require_first_turn_screen(store,dict(tasks=[]))
