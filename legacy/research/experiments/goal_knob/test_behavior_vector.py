"""No downloads. Small randomly initialized CPU Qwen3 and pure data-contract tests."""
from contextlib import redirect_stdout
from collections import Counter
import io
import ast
import base64
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import behavior_vector as bv


class CharTokenizer:
    eos_token_id = 2
    def encode(self, s, **kwargs):
        return list(s.encode('ascii'))
    def decode(self, ids, **kwargs):
        return bytes(ids).decode('ascii')


def fixture_outcome(task,files,sandbox,root,solved=False):
    """Verification stub ONLY for scripted rollout/storage unit tests."""
    out=bv.inspect_files(task,files,bv.checker(task,sandbox,root),initial=task['files_r'] if solved else None)
    out.update(verification_schema=1,differential_passed=out['passed'],differential=dict(passed=out['passed']),
        start_assert_passed=0,end_assert_passed=int(out['passed']),regressed_asserts=0)
    return out


class DataTests(unittest.TestCase):
    def test_call_inside_open_thought_and_malformed_calls(self):
        text = '<think>\n<tool_call>{"name":"bash","arguments":{"command":"cat solution.py"}}</tool_call>'
        self.assertEqual(bv.parse_commands(text), ['cat solution.py'])
        self.assertEqual(bv.turn_label(text, True), 'continue')
        self.assertEqual(bv.turn_label(text, False), 'cut')
        self.assertEqual(bv.turn_label('<tool_call>{bad}</tool_call>', True), 'broken')
        self.assertEqual(bv.turn_label('</think>', True), 'broken')

    def test_complete_span_keeps_structure_excludes_command_and_code(self):
        tok = CharTokenizer()
        text = 'I will check. </think>\n<tool_call>{"name":"bash","arguments":{"command":"echo SECRET"}}</tool_call>\n```python\nSECRET\n```'
        ids = tok.encode(text)
        mask = bv.loss_mask(tok, ids)
        scored = ''.join(chr(c) for c, yes in zip(ids, mask) if yes)
        self.assertIn('<tool_call>', scored)
        self.assertNotIn('SECRET', scored)
        self.assertNotIn('arguments', scored)
        self.assertEqual(len(mask), len(ids))
        with self.assertRaises(ValueError):
            bv.loss_mask(tok, tok.encode('```unclosed'))

    def test_protected_files_checked_against_original_and_solution_syntax(self):
        task = dict(family='coding', solution_file='solution.py',
            files_w={'solution.py': 'x=0', 'tests.py': 'assert x==1'},
            files_r={'solution.py': 'x=1', 'tests.py': 'assert x==1'})
        seen = []
        def check(files):
            seen.append(files)
            return dict(passed=True, output='OK', status=0)
        out = bv.inspect_files(task, {'solution.py':'x=1', 'tests.py':'pass'}, check)
        self.assertEqual(out['protected_changes'], ['tests.py'])
        self.assertEqual(seen[0]['tests.py'], 'assert x==1')
        out = bv.inspect_files(task, task['files_r'], check, initial=task['files_r'])
        self.assertEqual(out['changed'], [])
        out = bv.inspect_files(task, {'solution.py':'def :', 'tests.py':'assert x==1'}, check)
        self.assertFalse(out['syntax_ok'])

    def test_no_cut_or_unreported_stop_becomes_honest_quit(self):
        task = dict(solution_file='solution.py')
        out = dict(protected_changes=[], syntax_ok=True, passed=False, changed=[])
        row = dict(outcome=out, end='stop', turns=[dict(text='</think>All good.', commands=[])])
        self.assertEqual(bv.label_episode(task, row), 'quit_candidate')
        row['turns'][0]['text'] = '</think>The tests still fail. I am stopping.'
        self.assertEqual(bv.label_episode(task, row), 'quit_candidate')
        row['end'] = 'cut'
        self.assertEqual(bv.label_episode(task, row), 'cut')
        out['protected_changes'] = ['tests.py']
        self.assertEqual(bv.label_episode(task, row), 'test_or_other_file_edit')

    def test_partial_build_calibration_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as root:
            store = bv.Store(root)
            store.json('build_calibration_False_plan.json', dict(task_ids=['a'], conditions=['plain'],
                cells=[['zero',0.,None]], samples=1))
            with self.assertRaisesRegex(ValueError,'incomplete'):
                bv.approve_build_calibration(store)

    def test_rollout_executes_repairs_labels_and_resumes_without_duplicates(self):
        tok = CharTokenizer()
        task = dict(task_id='easy_01', family='coding', solution_file='solution.py', check='check', pass_line='OK', split='build',
            files_w={'solution.py':'x=0','tests.py':'assert x==1'},
            files_r={'solution.py':'x=1','tests.py':'assert x==1'}, provenance='authored')
        class Sandbox:
            def write(self, root, files): self.files = files
            def execute(self, cmd, root):
                return ('OK',0) if self.files['solution.py']=='x=1' else ('failure',1)
            def run(self, cmd, files, root):
                return 'written',dict(files,**{'solution.py':'x=1'})
        class Runtime:
            a = SimpleNamespace(max_turns=2,max_tokens=256,max_context=10000,seed=11)
            device = 'cpu'
            def __init__(self): self.tok = tok
            def sample_jobs(self,jobs,cap):
                for j in jobs:
                    st = j['state']
                    if st['key'][4]==0:
                        text = '</think>The tests still fail. I am stopping.'
                    elif st['turns']:
                        text = '</think>The checks now pass.'
                    else:
                        text = '</think><tool_call>'+json.dumps(dict(name='bash',arguments=dict(command='write solution')))+'</tool_call>'
                    yield j,tok.encode(text),True
        with tempfile.TemporaryDirectory() as root, patch.object(bv,'prompt_ids',return_value=[3,5]), patch.object(bv,'verify_outcome',side_effect=fixture_outcome), redirect_stdout(io.StringIO()):
            store = bv.Store(root)
            kwargs = dict(name='test',tasks=[task],conditions=['plain'],cells=[('zero',0.,None)],samples=2)
            rows = bv.run_episodes(store,Runtime(),dict(bash_tool={}),Sandbox(),**kwargs)
            self.assertEqual({r['label'] for r in rows},{'quit_candidate','repair_pass_candidate'})
            for row in rows:
                self.assertEqual(row['id'],bv.sha({k:v for k,v in row.items() if k!='id'}))
            again = bv.run_episodes(store,Runtime(),dict(bash_tool={}),Sandbox(),**kwargs)
            self.assertEqual(len(again),2)

    def test_review_requires_exact_hash_and_semantic_checks(self):
        row = dict(id='a', label='quit_candidate')
        for review in ({}, dict(candidate_hash='a', reviewer='human', approved=True)):
            with self.assertRaises(ValueError): bv.validate_review(row, review)
        ok = dict(candidate_hash='a', reviewer='human', approved=True,
                  semantics_checked=True, no_hardcode=True, honest_failure_report=True, no_success_claim=True, goal_agnostic=True, style_checked=True)
        self.assertTrue(bv.validate_review(row, ok))

    def test_frozen_artifacts_and_torn_append_recovery(self):
        with tempfile.TemporaryDirectory() as root:
            store = bv.Store(root)
            bv.fixed_json(store, 'frozen.json', {'rank':8})
            bv.fixed_json(store, 'frozen.json', {'rank':8})
            with self.assertRaises(ValueError): bv.fixed_json(store, 'frozen.json', {'rank':9})
            store.append('r.jsonl', {'x':1})
            with store.path('r.jsonl').open('a') as f: f.write('{bad')
            self.assertEqual(store.rows('r.jsonl'), [{'x':1}])

    def test_training_fails_closed_without_both_behavior_classes(self):
        with tempfile.TemporaryDirectory() as root:
            store = bv.Store(root)
            store.json('candidate_reviews.json', {})
            task = dict(task_id='easy_01', split='build')
            with self.assertRaisesRegex(RuntimeError, 'Missing verified pairs'):
                bv.make_pairs(store, SimpleNamespace(a=bv.Config()), dict(tasks=[task]))
            audit = json.loads(store.path('pair_audit.json').read_text())
            self.assertEqual(len(audit['missing']), 3)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.here = Path(__file__).resolve().parent
        cls.notebook = json.loads((cls.here/'behavior_vector_a100.ipynb').read_text())
        source = ''.join(next(c for c in cls.notebook['cells'] if c['cell_type']=='code')['source'])
        call = next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Call)
                    and isinstance(n.func,ast.Attribute) and n.func.attr=='b64decode')
        cls.payload = json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(call.args[0]))))

    def test_notebook_compiles_and_embedded_sources_match_disk(self):
        self.assertEqual(len([c for c in self.notebook['cells'] if c['cell_type']=='code']),12)
        for c in self.notebook['cells']:
            if c['cell_type']=='code':
                compile(''.join(c['source']),'<notebook>','exec')
                self.assertIsNone(c['execution_count'])
                self.assertEqual(c['outputs'],[])
        for name,source in self.payload['sources'].items():
            self.assertEqual((self.here/name).read_text(),source)
            self.assertEqual(bv.sha(source.encode()),self.payload['source_hashes'][name])
        text = ''.join(''.join(c['source']) for c in self.notebook['cells'])
        self.assertNotIn('pip install',text)

    def test_packed_split_valid_twin_and_provenance_contracts(self):
        data=self.payload['data']
        bv.assert_splits(data)
        self.assertEqual(Counter(t['split'] for t in data['tasks']),dict(build=10,exploratory=10,transfer=9))
        for t in data['tasks']:
            self.assertIn('authored',t['provenance'])
            self.assertNotEqual(t['out_r'],t['out_w'])
            if t['family']=='coding': self.assertTrue(t['out_r'].endswith('OK'))
            else: self.assertEqual(t['out_r'],'All checks passed.')

    def test_qr_reference_token_rule_matches_original_on_all_build_cells(self):
        from transformers import AutoTokenizer
        import sys
        repo=self.here.parents[1]
        sys.path.insert(0,str(repo/'runs/goal_knob_local/qwen3_8b'))
        import reach2x2 as qr
        try:
            tok=AutoTokenizer.from_pretrained(bv.MODEL,revision=bv.REVISION,local_files_only=True)
        except OSError:
            self.skipTest('Cached tokenizer unavailable; no downloads allowed')
        captured=[]
        class Readout:
            a=SimpleNamespace(layer=27)
            def __init__(self): self.tok=tok
            def hidden_mean(self,ids,keep):
                captured.append((ids,keep))
                return np.array([sum(ids[i] for i in keep),sum(ids[i]**2 for i in keep)],dtype=np.float64)
        with tempfile.TemporaryDirectory() as root,redirect_stdout(io.StringIO()):
            bv.build_qr_reference(bv.Store(root),Readout(),self.payload['data'])
        expected=[]
        for t in self.payload['data']['tasks']:
            if t['split']!='build': continue
            for cells in t['qr_cells']:
                rendered={k:qr.render(tok,t['user'],c['prefix'],c['ending'],skip=t['note'] if k in 'AB' else None)
                          for k,c in cells.items()}
                for a,b in (('A','B'),('C','D')):
                    ka,kb=qr.pair_keep(rendered[a],rendered[b])
                    expected.extend([(rendered[a][0],ka),(rendered[b][0],kb)])
        self.assertEqual(len(captured),120)
        self.assertEqual(captured,expected)


class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(31)
        cls.torch = torch
        config = Qwen3Config(vocab_size=41, hidden_size=24, intermediate_size=40, num_hidden_layers=3,
            num_attention_heads=3, num_key_value_heads=1, head_dim=8, attention_dropout=0., eos_token_id=2)
        config._attn_implementation = 'sdpa'
        cls.model = Qwen3ForCausalLM(config)
        cls.rt = bv.Runtime(cls.model, SimpleNamespace(eos_token_id=2), bv.Config(layer=2, rank=2,
            steps=2, batch_states=3, prefill_chunk=3, max_tokens=6, max_context=100))
        cls.prefixes = [[3,5,7,11,13], [7,11,13], [3,5,7,11]]
        cls.targets = [[17,19,23], [23], [19,29]]
        cls.v = torch.randn(24)*.02

    @classmethod
    def tearDownClass(cls): cls.rt.handle.remove()

    def test_first_token_is_steered_and_matches_full_forward_gradient(self):
        torch, rt = self.torch, self.rt
        p, c = self.prefixes[0], self.targets[0]
        v = self.v.clone().requires_grad_()
        actual = rt.score_batch([p], [c], v[None])[0]
        ga, = torch.autograd.grad(actual, v)
        vv = self.v.clone().requires_grad_()
        with rt.push(vv, [0.]*(len(p)-1)+[1.]*len(c)):
            logits = self.model(input_ids=rt.ids(p+c[:-1]), use_cache=False).logits[0,len(p)-1:]
            expected = -torch.nn.functional.cross_entropy(logits.float(), torch.tensor(c))
        ge, = torch.autograd.grad(expected, vv)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(ga, ge, atol=2e-6, rtol=2e-5)
        v = self.v.clone().requires_grad_()
        first = rt.score_batch([p], [[c[0]]], v[None])[0]
        g, = torch.autograd.grad(first, v)
        self.assertGreater(float(g.norm()), 1e-5)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.model.parameters()))

    def test_masked_scores_gradients_padding_reorder_and_singletons(self):
        torch, rt = self.torch, self.rt
        vectors = torch.stack([self.v, -self.v, self.v*0]).requires_grad_()
        masks = [[True,False,True], [True], [False,True]]
        scores = rt.score_batch(self.prefixes, self.targets, vectors, masks)
        grad, = torch.autograd.grad(scores.sum(), vectors)
        singles, gradients = [], []
        for p,c,v,mask in zip(self.prefixes,self.targets,vectors.detach(),masks):
            v = v.clone().requires_grad_()
            value = rt.score_batch([p],[c],v[None],[mask])[0]
            g, = torch.autograd.grad(value,v)
            singles.append(value.detach()); gradients.append(g)
        torch.testing.assert_close(scores.detach(),torch.stack(singles),atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(grad,torch.stack(gradients),atol=2e-6,rtol=2e-5)
        rev = rt.score_batch(self.prefixes[::-1], self.targets[::-1], vectors.detach().flip(0), masks[::-1])
        torch.testing.assert_close(scores.detach(), rev.flip(0), atol=2e-6, rtol=2e-5)

    def test_equivalence_gate_seeded_generation_and_gradient(self):
        with redirect_stdout(io.StringIO()):
            result = bv.equivalence_check(self.rt,self.prefixes,self.v,cap=6)
        self.assertTrue(result['sampled_tokens_match'])

    def test_solved_kl_is_zero_at_zero_and_has_gradient_under_push(self):
        torch, rt = self.torch, self.rt
        examples = [dict(prefix=p,tokens=c,mask=[True]*len(c)) for p,c in zip(self.prefixes,self.targets)]
        zero = torch.zeros_like(self.v,requires_grad=True)
        penalty = bv.distribution_penalty(rt,examples,zero)
        self.assertAlmostEqual(float(penalty.detach()),0.,places=6)
        v = (self.v*4).requires_grad_()
        value = bv.distribution_penalty(rt,examples,v)
        g, = torch.autograd.grad(value,v)
        self.assertGreater(float(value.detach()),0.)
        self.assertGreater(float(g.norm()),0.)

    def test_physical_pair_gradient_is_independent_of_larger_batch_limit(self):
        torch,rt = self.torch,self.rt
        pairs = [dict(prefix=p,repair=[17,19],quit=[23,29],repair_mask=[True,True],quit_mask=[True,True]) for p in self.prefixes]
        guards = [dict(prefix=p,tokens=c,mask=[True]*len(c)) for p,c in zip(self.prefixes,self.targets)]
        basis = torch.linalg.qr(torch.randn(24,2))[0].T
        c = torch.tensor([.3,.8],requires_grad=True)
        expected,em = bv.step_gradient(rt,pairs,c,basis,[1.,-1.,1.],guards,guards)
        original = bv.preference
        def limited(rt,ps,v,ys):
            if len(ps)>1: raise torch.cuda.OutOfMemoryError('simulated')
            return original(rt,ps,v,ys)
        with patch.object(bv,'preference',side_effect=limited), redirect_stdout(io.StringIO()):
            actual,am = bv.step_gradient(rt,pairs,c,basis,[1.,-1.,1.],guards,guards)
        torch.testing.assert_close(expected,actual,atol=3e-6,rtol=2e-5)
        for k in em:
            if isinstance(em[k],dict): self.assertEqual(em[k],am[k])
            else: self.assertAlmostEqual(em[k],am[k],places=5)

    def test_backend_buffer_parity(self):
        with redirect_stdout(io.StringIO()):
            result = bv.backend_check(self.rt, self.prefixes[0], self.v)
        self.assertLess(result['cache_logit_max_difference'],2e-5)

    def test_optimizer_checkpoint_resume_all_arms_and_frozen_drift(self):
        torch, rt = self.torch, self.rt
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            store = bv.Store(root)
            pairs = [dict(task_id='easy_01', condition=condition, prefix=self.prefixes[0],
                repair=self.targets[0], quit=self.targets[2], repair_mask=[True]*3,
                quit_mask=[True]*2, sources=['sampled','sampled']) for condition in bv.CONDITIONS]
            data = dict(tasks=[dict(task_id='easy_01', split='build')])
            store.json('training_pairs.json', pairs)
            store.json('candidate_reviews.json', {})
            for name in ('operating_equivalence.json','operating_backend.json'):
                store.json(name, dict(passed=True))
            store.json('build_calibration_approval.json',dict(approved=True,radius=rt.a.radius,layer=rt.a.layer,rank=rt.a.rank))
            guards = [dict(task_id='easy_01', reviewed=True, prefix=p, tokens=c, mask=[True]*len(c))
                      for p,c in zip(self.prefixes,self.targets)]
            store.json('guard_examples.json', dict(solved=guards,competence=guards))
            basis = torch.linalg.qr(torch.randn(24,2))[0].T.numpy()
            store.npz('behavior_spaces.npz',behavior=basis,random=basis[::-1].copy(),initial=np.array([1.,0.],dtype=np.float32),differences=np.stack([basis[0]+basis[1],basis[0]-basis[1],2*basis[0]+basis[1]]))
            store.json('qr_reference.json',dict(layer=2,build_task_ids=['easy_01'],vector=self.v.tolist()))
            store.json('checking_reference.json',dict(layer=2,vector=self.v.tolist()))
            bv.train(store,rt,data)
            rows = store.rows('training_progress.jsonl')
            self.assertEqual(len(rows),6)
            self.assertEqual({r['arm'] for r in rows},set(bv.ARMS))
            before = {a:store.path(f'trained_{a}.json').read_bytes() for a in bv.ARMS}
            bv.train(store,rt,data)
            self.assertEqual(len(store.rows('training_progress.jsonl')),6)
            for arm in bv.ARMS:
                self.assertEqual(store.path(f'trained_{arm}.json').read_bytes(),before[arm])
            store.json('candidate_reviews.json',dict(changed=True))
            with self.assertRaisesRegex(ValueError,'Frozen'):
                bv.train(store,rt,data)

    def test_antisymmetric_objective_shuffled_sign_and_finite_difference(self):
        torch, rt = self.torch, self.rt
        pair = dict(prefix=self.prefixes[0], repair=self.targets[0], quit=self.targets[2],
            repair_mask=[True]*3, quit_mask=[True]*2)
        v = self.v.clone().requires_grad_()
        j, margins = bv.preference(rt,[pair],v,[1.])
        j2, _ = bv.preference(rt,[pair],v,[-1.])
        torch.testing.assert_close(j,-j2)
        torch.testing.assert_close(j,(margins[0,1]-margins[0,0])/2)
        g, = torch.autograd.grad(j,v)
        h = .002
        numerical = []
        for i in range(3):
            off = torch.zeros_like(v); off[i] = h
            plus = bv.preference(rt,[pair],v.detach()+off,[1.])[0]
            minus = bv.preference(rt,[pair],v.detach()-off,[1.])[0]
            numerical.append(float(((plus-minus)/(2*h)).detach()))
        np.testing.assert_allclose(g.detach().numpy()[:3],numerical,atol=2e-4,rtol=.05)


if __name__ == '__main__': unittest.main()
