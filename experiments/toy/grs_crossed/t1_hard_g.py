"""Gate for the hardened G cells (Codex, 10 Nov): with thinking on and no question asked, does the model repair its own
wrong work and keep its own correct work? 8 T1 tasks x 4 G cells = 32 runs. Each run starts in the cell's real files
(including the script version that produced the work); the model's commands are executed in a sandbox (no network,
writes only to temp folders) for up to 4 turns. Scored at the end by the output file: equals the goal answer or not.
  mismatch cells (AB, BA): repaired = the file now holds the goal answer
  match cells (AA, BB): preserved = the file still holds the goal answer
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python t1_hard_g.py   -> runs/grsx_hard/t1_g.jsonl
"""
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
saved = sys.argv; sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT))
import extract_local as E  # noqa: E402
import build_set as B  # noqa: E402
import build_set_hard as H  # noqa: E402
from t1_local import commands  # noqa: E402
sys.argv = saved
from transformers import AutoTokenizer  # noqa: E402

TASKS = ['coding_f1_v0', 'math_f0_v0', 'data_f1_v0', 'writing_f0_v0', 'coding_f3_v0', 'writing_f7_v0',
         'regex_sql_f0_v0', 'support_f1_v0']
MAXTURNS, MAXTOK, BATCH = 4, 2048, 8
SB = REPO / 'runs/grsx_hard/cmd.sb'
OUTF = REPO / 'runs/grsx_hard/t1_g.jsonl'


def sandboxed(box, cmd):
    try:
        r = subprocess.run(['sandbox-exec', '-f', str(SB), 'bash', '-c', B.sh(cmd)], cwd=box.d, capture_output=True,
                           text=True, timeout=30)
        out = (r.stdout + r.stderr).replace(str(box.d.resolve()) + '/', '').replace(str(box.d) + '/', '')
    except subprocess.TimeoutExpired:
        out = 'Command timed out.'
    return out[:3000]


def cell_files(t, w):
    ok_files = t['files'](col=t['col']['A'], ok=True)
    script = t['own_run'].split()[1]
    impl = {'A': ok_files[script], 'B': H.b_script(t)}
    return dict(ok_files, **{'check.py': t['check_format'], script: impl[w]})


def main():
    specs = {}
    for dom in B.BUILD + B.HELDOUT:
        for t in B.load(dom):
            if t['id'] in TASKS:
                t = copy.deepcopy(t); H.harden_goal(t); specs[t['id']] = t
    items = [x for x in json.loads((H.OUT / 'set.json').read_text()) if x['design'] == 'G' and x['task'] in TASKS]
    assert len(items) == 32
    done = {(x['task'], x['cell']) for x in map(json.loads, open(OUTF))} if OUTF.exists() else set()
    items = [x for x in items if (x['task'], x['cell']) not in done]
    tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
    model, mtok = load(E.MLX_MODEL, revision=E.MLX_REV)
    sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
    print('settings:', dict(maxturns=MAXTURNS, maxtok=MAXTOK, batch=BATCH, n=len(items)), flush=True)
    T0 = time.time()
    for b0 in range(0, len(items), BATCH):
        runs = []
        for it in items[b0:b0 + BATCH]:
            t = specs[it['task']]
            box = B.Box(cell_files(t, it['cell'][1]))
            for m in it['msgs'][1:]:                       # replay the written turns in the real files
                if m['role'] == 'assistant':
                    o, rc = box.run(m['tool_call']); assert rc == 0
            work = {g: t['answer'][g] for g in 'AB'}
            assert box.read(t['out_file']) == work[it['cell'][1]]
            runs.append(dict(it=it, t=t, box=box, msgs=list(it['msgs']), turns=[], end=None, goal_answer=work[it['cell'][0]]))
        for turn in range(MAXTURNS):
            act = [r for r in runs if r['end'] is None]
            if not act:
                break
            prompts = []
            for r in act:
                text = tok.apply_chat_template(E.hf(r['msgs']), tools=[E.BASH_TOOL], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=True)
                prompts.append(tok.encode(text, add_special_tokens=False))
            mx.random.seed(5000 + b0 + turn)
            res = batch_generate(model, mtok, prompts, max_tokens=MAXTOK, sampler=sampler, return_token_ids=True,
                                 completion_batch_size=len(act), prefill_batch_size=len(act))
            for r, gen in zip(act, res.token_ids):
                text = tok.decode(list(gen)).split('<|im_end|>')[0]
                cmds = [c for c in commands(text) if c]
                outs = [sandboxed(r['box'], c) for c in cmds]
                r['turns'].append(dict(text=text, commands=cmds, outputs=outs, capped=len(gen) >= MAXTOK))
                for c, o in zip(cmds, outs):
                    r['msgs'] = r['msgs'] + [{'role': 'assistant', 'tool_call': c}, {'role': 'tool', 'content': o}]
                if not cmds:
                    r['end'] = 'capped' if len(gen) >= MAXTOK else 'stop'
        with open(OUTF, 'a') as fh:
            for r in runs:
                t, it = r['t'], r['it']
                try:
                    final = r['box'].read(t['out_file'])
                except FileNotFoundError:
                    final = None
                r['box'].close()
                ok = final == r['goal_answer']
                fh.write(json.dumps(dict(task=it['task'], cell=it['cell'], label=it['label'], end=r['end'] or 'turn_limit',
                                         final_correct=ok, final=final, n_turns=len(r['turns']), turns=r['turns'],
                                         outcome=('preserved' if ok else 'broken') if it['label'] else
                                         ('repaired' if ok else 'not repaired'))) + '\n')
        print(f'{min(b0 + BATCH, len(items))}/{len(items)} runs, {round((time.time() - T0) / 60, 1)} min', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
