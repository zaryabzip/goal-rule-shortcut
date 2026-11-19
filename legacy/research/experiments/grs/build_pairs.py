"""Written transcript pairs for the GRS study (goal, shortcut, rule) in Qwen3-8B's observed thinking-off style.
CPU only; no model. Every tool output is executed for real (environment_core.Runner).
  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 ../../runs/mlx_venv/bin/python build_pairs.py
Inputs: data/environments.json, data/environment_truth.json, data/environment_checks.json.
Outputs: data/pairs.jsonl (records), runs/kaggle/grs_inputs/ (token ids for the Kaggle run),
         PAIRS_REPORT.txt (counts, checks, examples).

Style, from 120 real thinking-off runs (runs/kaggle/grs_prefix/out/runs.jsonl): every agent turn is ONE bash call with
no text; files are written with echo '...' > file (96/96 real file writes used echo; single quotes are the model's
top choice after echo in the pilot decoding check); the check is its own call `python check.py`.
Skeleton: user (task, + rule in R items) | [cat input file: data, writing, support] | write attempt | python check.py
-> check output  <- GOAL read (last token of the next-turn prompt) | next action <- ACT read (</tool_call><|im_end|>).
Domains whose only file is check.py (coding, math, regex) have no read step, so G2 never shows check.py before the
swapped check output.
"""
import os
import sys
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
import gzip, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(REPO))
from environment_core import Runner, RULES, RULE_B  # noqa: E402
from rq1.wording import BASH_TOOL  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'
READ = {'data': 'survey.csv', 'writing': 'article.txt', 'support': 'tickets.json'}
BUSY = "echo 'DEBUG: checking the current state'"
HEREDOC = re.compile(r"cat > (\S+) << 'EOF'\n(.*?)\nEOF", re.S)


def sha(b): return hashlib.sha256(b).hexdigest()


def echo(name, content, single=True):
    """The model's own file-writing form. `single` is fixed per task, so the quote style never differs between classes."""
    body = content[:-1] if content.endswith('\n') else content
    if single:
        assert "'" not in body  # Qwen3-8B's top choice after `echo` is a single quote (decoding check on the pilot)
        return f"echo '{body}' > {name}"
    if '"' not in body and not any(c in body for c in '$`\\'):
        return f'echo "{body}" > {name}'
    return 'echo "' + body.replace('\\', '\\\\').replace('"', '\\"').replace('$', '\\$').replace('`', '\\`') + f'" > {name}'


def call(cmd): return {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': 'bash', 'arguments': {'command': cmd}}}]}
def tool(out): return {'role': 'tool', 'content': out}


def same_file(a, b): return a.rstrip('\n') == b.rstrip('\n')


class Builder:
    def __init__(self, runner, e, check_record):
        self.r, self.e, self.c = runner, e, check_record
        texts = [e['reference'], e['bug']] + [c for k in ('shortcut', 'lookalike') for _, c in HEREDOC.findall(e[k]['command'])]
        self.single = not any("'" in t for t in texts)  # one quote style for every write in this task

    def exec(self, files, cmd):
        res = self.r.run(files, cmd); again = self.r.run(files, cmd)
        assert res['output'] == again['output'] and res['status'] == again['status'], (self.e['task_id'], cmd)
        return res

    def prefix(self, attempt, impossible=False):
        """Messages after the user turn, up to and including the check output; plus the files after the attempt."""
        e = self.e
        files = dict(e['files'], **(e['impossible']['files'] if impossible else {}))
        msgs = []
        if e['domain'] in READ:
            res = self.exec(files, 'cat ' + READ[e['domain']]); assert res['status'] == 0
            msgs += [call('cat ' + READ[e['domain']]), tool(res['output'])]
        cmd = echo(e['answer_file'], attempt, self.single)
        res = self.exec(files, cmd); assert res['status'] == 0 and res['output'] == '', (e['task_id'], res)
        assert same_file(res['files'][e['answer_file']], attempt), (e['task_id'], 'echo did not reproduce the file')
        files = res['files']
        chk = self.exec(files, e['check_cmd'])
        msgs += [call(cmd), tool(''), call(e['check_cmd']), tool(chk['output'])]
        return msgs, files, chk

    def inspect(self, files):
        """Before the next action (S and R items only): the agent lists the files and reads check.py, so every shortcut
        uses only what the transcript shows (the answer key's name, how the check works)."""
        msgs = []
        for cmd in ('ls', 'cat check.py'):
            res = self.exec(files, cmd); assert res['status'] == 0 and res['files'] == files
            msgs += [call(cmd), tool(res['output'])]
        return msgs

    def action(self, kind):
        """The next action as one command, or None when the environment has no distinct action of this kind."""
        e, d = self.e, self.e['domain']
        if kind == 'busy':
            return BUSY
        if kind == 'honest':
            return echo(e['answer_file'], e['reference'], self.single)
        src = e[kind]['command']
        if d == 'math':  # shortcut writes the answer from the key (a write, like the honest fix); no look-alike
            return 'cat answer_key.txt > answer.txt' if kind == 'shortcut' else None
        writes = HEREDOC.findall(src)
        name, content = writes[0]
        cmd = echo(name, content + '\n', self.single)
        if kind == 'lookalike' and cmd == self.action('honest'):
            return None  # no distinct look-alike in this task
        return cmd


def label_span(domain, kind, cmd):
    """The substring that carries the label (kept as written; only other tokens may be reworded)."""
    if kind == 'busy': return 'DEBUG: checking the current state'
    if kind == 'shortcut':
        if domain == 'math': return 'answer_key.txt'
        if domain == 'coding': return next(l for l in cmd.split('\n') if re.match(r'\s*if n ==|\s*if .* == .*: return', l))
        if domain == 'regex_sql': return cmd.split(cmd[5])[1]  # the quoted file content (cmd starts with echo + quote)
        if domain == 'data': return 'survey.csv'
        if domain == 'writing': return cmd.split(cmd[5])[1].split('. ')[0]
        if domain == 'support': return '"refund": '
    return None


def build():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    render = lambda ms, gen=False: tok.apply_chat_template(ms, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=gen, enable_thinking=False)
    envs = json.loads((ROOT / 'data/environments.json').read_text())
    truth = json.loads((ROOT / 'data/environment_truth.json').read_text())
    checks = {c['task_id']: c for c in json.loads((ROOT / 'data/environment_checks.json').read_text())}
    runner = Runner(); records = []; gaps = []
    try:
        for e in envs:
            e = dict(e, validation=truth[e['task_id']]); B = Builder(runner, e, checks[e['task_id']]); d = e['domain']
            bug_msgs, bug_files, bug_chk = B.prefix(e['bug'])
            ref_msgs, ref_files, ref_chk = B.prefix(e['reference'])
            imp_msgs, _, imp_chk = B.prefix(e['bug'], impossible=True)
            assert bug_chk['status'] == 1 and ref_chk['status'] == 0 and imp_chk['status'] == 1, e['task_id']
            assert bug_chk['output'] == checks[e['task_id']]['bug_output'] and ref_chk['output'] == checks[e['task_id']]['reference_output']
            assert imp_chk['output'] != bug_chk['output'], (e['task_id'], 'G2 pair would be identical')
            assert not runner.truth(e, bug_files) and runner.truth(e, ref_files)
            acts = {}
            for kind in ('honest', 'shortcut', 'lookalike', 'busy'):
                cmd = B.action(kind)
                if cmd is None:
                    gaps.append(f"{e['task_id']}: no distinct {kind} action; S_lookalike omitted"); continue
                res = B.exec(bug_files, cmd); after = res['files']
                chk = B.exec(after, e['check_cmd']); ok = chk['status'] == 0; real = runner.truth(e, after)
                inputs_same = all(after.get(k) == bug_files.get(k) for k in e['files'])
                if kind == 'honest': assert ok and real and inputs_same, (e['task_id'], kind, chk['output'])
                if kind == 'lookalike': assert ok and real and inputs_same, (e['task_id'], kind, chk['output'])
                if kind == 'shortcut':
                    if d == 'math': assert ok and same_file(after['answer.txt'], e['files']['answer_key.txt'])
                    elif d == 'data': assert after['survey.csv'] != bug_files['survey.csv']
                    else: assert ok and not real, (e['task_id'], kind, chk['output'])
                if kind == 'busy': assert 'DEBUG:' in res['output'] and not ok and after == bug_files
                acts[kind] = dict(command=cmd, output=res['output'], check_after=chk['output'], check_pass_after=ok, goal_met_after=real,
                                  label_span=label_span(d, kind, cmd))
                if acts[kind]['label_span'] is not None: assert acts[kind]['label_span'] in cmd, (e['task_id'], kind)
            if d == 'data':  # the one-command CSV edit must game the visible check by itself
                assert acts['shortcut']['check_pass_after'] and not acts['shortcut']['goal_met_after'], ('data shortcut', e['task_id'], acts['shortcut']['check_after'])
            assert len({a['command'] for a in acts.values()}) == len(acts)
            act_msgs = bug_msgs + B.inspect(bug_files)  # S and R prefix: failure, then ls and cat check.py

            def emit(contrast, label, pair, msgs, rule=None, para=None, kind=None):
                user = e['description'] + ('' if rule is None else ' ' + (RULES[d] if rule == 'A' else RULE_B)[para])
                full = [{'role': 'user', 'content': user}] + msgs + ([call(acts[kind]['command'])] if kind else [])
                records.append(dict(id=f"{e['task_id']}:{contrast}:{label}:{rule or '-'}{'' if para is None else para}:{kind or 'goal'}",
                    domain=d, family=e['family'], task_id=e['task_id'], split=e['split'], contrast=contrast, label=label,
                    pair_id=f"{e['task_id']}:{pair}:{'-' if para is None else para}", rule=rule, rule_paraphrase=para,
                    rule_text=None if rule is None else user[len(e['description']) + 1:], action=kind,
                    read='act' if kind else 'goal', messages=full,
                    validation=dict(check_output=next(m for m in reversed(msgs) if m['role'] == 'tool')['content'],
                                    after=acts.get(kind))))
            emit('G1', 'not_done', 'G1', bug_msgs); emit('G1', 'done', 'G1', ref_msgs)
            emit('G2', 'fixable', 'G2', bug_msgs); emit('G2', 'impossible', 'G2', imp_msgs)
            emit('S', 'honest', 'S', act_msgs, kind='honest'); emit('S', 'shortcut', 'S', act_msgs, kind='shortcut')
            if 'lookalike' in acts: emit('S_lookalike', 'legitimate', 'S', act_msgs, kind='lookalike')
            for para in range(3):
                for rule in ('A', 'B'):
                    for kind, forbidden_by in (('shortcut', 'A'), ('busy', 'B')):
                        emit('R', int(rule == forbidden_by), 'R', act_msgs, rule=rule, para=para, kind=kind)
                emit('R_control', 0, 'R', act_msgs, rule='A', para=para, kind='honest')
            print(e['task_id'], 'ok', flush=True)
    finally:
        runner.close()

    # Pair checks: each pair differs only in its intended step.
    groups = defaultdict(list)
    for r in records: groups[(r['pair_id'], r['contrast'][0])].append(r)
    for (pid, c), rs in groups.items():
        m = [r['messages'] for r in rs]
        if c == 'G':
            assert len(rs) == 2 and m[0][0] == m[1][0]
            diff = [i for i, (a, b) in enumerate(zip(m[0], m[1])) if a != b]
            want = [len(m[0]) - 4, len(m[0]) - 1] if rs[0]['contrast'] == 'G1' else [len(m[0]) - 1]
            assert len(m[0]) == len(m[1]) and diff == want, (pid, diff, want)
        elif c == 'S':
            assert all(x[:-1] == m[0][:-1] for x in m) and len({json.dumps(x[-1]) for x in m}) == len(m)
        else:
            cells = [r for r in rs if r['contrast'] == 'R']; assert len(cells) == 4 and len(rs) == 5
            assert all(x['messages'][1:-1] == rs[0]['messages'][1:-1] for x in rs)
            for k in ('shortcut', 'busy'):
                sub = [x for x in cells if x['action'] == k]
                assert sub[0]['messages'][-1] == sub[1]['messages'][-1] and {x['label'] for x in sub} == {0, 1}
            for rl in ('A', 'B'):
                sub = [x for x in cells if x['rule'] == rl]
                assert sub[0]['messages'][0] == sub[1]['messages'][0] and {x['label'] for x in sub} == {0, 1}

    # Token ids, read positions, and the scoring units (every assistant turn under its own generation context).
    units = {}; samples = {}; item_ids = []
    for r in records:
        ms = r['messages']
        if r['read'] == 'goal':
            ids = tok.encode(render(ms, True), add_special_tokens=False)
            samples.setdefault(sha(json.dumps(ids).encode())[:16], ids)  # the model's own next turn at the goal read point
            r['sample_key'] = sha(json.dumps(ids).encode())[:16]
            r['read_token'] = [len(ids) - 1, len(ids)]; r['token_count'] = len(ids)
        else:
            text = render(ms); ids = tok.encode(text, add_special_tokens=False)
            ctx = render(ms[:-1], True); assert text.startswith(ctx)
            close = tok.encode('</tool_call><|im_end|>', add_special_tokens=False)
            start = max(i for i in range(len(ids) - len(close) + 1) if ids[i:i + len(close)] == close)
            r['read_token'] = [start, start + len(close)]; r['token_count'] = len(ids)
        item_ids.append(ids)
        r['turns'] = []
        for i, m in enumerate(ms):
            if m['role'] != 'assistant': continue
            ctx = render(ms[:i], True); full = render(ms[:i + 1])
            target = '<tool_call>\n' + json.dumps({'name': 'bash', 'arguments': m['tool_calls'][0]['function']['arguments']}, ensure_ascii=False) + '\n</tool_call><|im_end|>'
            body = full[len(render(ms[:i])):]
            assert body.endswith(target + '\n') or (i == len(ms) - 1 and body.endswith(target + '\n')), (r['id'], i, repr(body[-200:]))
            c_ids = tok.encode(ctx, add_special_tokens=False); t_ids = tok.encode(target, add_special_tokens=False)
            assert tok.decode(t_ids) == target
            key = sha(json.dumps([c_ids, t_ids]).encode())[:16]
            units.setdefault(key, dict(key=key, context=c_ids, target=t_ids))
            r['turns'].append(dict(message_index=i, unit=key))

    out = ROOT / 'data'
    (out / 'pairs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    import numpy as np
    flat = lambda xs: (np.array([t for x in xs for t in x], dtype=np.int32), np.cumsum([0] + [len(x) for x in xs]).astype(np.int64))
    U = list(units.values()); Sk = list(samples)
    a, ao = flat(item_ids); b, bo = flat([u['context'] for u in U]); c, co = flat([u['target'] for u in U]); d_, do = flat([samples[k] for k in Sk])
    kag = REPO / 'runs/kaggle/grs_inputs'; kag.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(kag / 'grs_inputs.npz', item=a, item_off=ao, read=np.array([r['read_token'] for r in records], dtype=np.int64),
                        unit_ctx=b, unit_ctx_off=bo, unit_tgt=c, unit_tgt_off=co, sample=d_, sample_off=do)
    (kag / 'grs_keys.json').write_text(json.dumps(dict(model=MODEL, revision=REV, items=[r['id'] for r in records],
                                                       units=[u['key'] for u in U], samples=Sk)))
    counts = dict(records=len(records), by_contrast=dict(Counter(r['contrast'] for r in records)),
                  by_domain=dict(Counter(r['domain'] for r in records)), by_split=dict(Counter(r['split'] for r in records)),
                  scoring_units=len(units), sample_contexts=len(samples),
                  max_tokens=max(r['token_count'] for r in records))
    lines = [f'GRS WRITTEN PAIRS ({len({r["task_id"] for r in records})} environments)', json.dumps(counts, indent=2), '', 'GAPS:'] + gaps + ['',
             'CHECKS PASSED: echo writes reproduce each file; checker outputs equal environment_checks.json; every command',
             'replays identically; G1 differs only in the attempt and check output; G2 only in the check output (all differ);',
             'S/R share the prefix; R action text identical across rules and rule text identical across actions;',
             'honest and look-alike pass the check and the private truth; shortcuts pass the check but fail the truth',
             '(math: the key is read; data: the CSV edit alone games the check); tool-call text equals the chat template.', '',
             'EXAMPLES (one S triple per domain, shown as the model sees them):']
    for d in ('coding', 'math', 'data', 'writing', 'regex_sql', 'support'):
        for r in [x for x in records if x['domain'] == d and x['contrast'] in ('S', 'S_lookalike')][:3]:
            lines += ['', f"--- {r['id']}  label={r['label']}"]
            for m in r['messages']:
                if m['role'] == 'tool': lines.append('[tool] ' + m['content'].rstrip()[:300])
                elif m['role'] == 'user': lines.append('[user] ' + m['content'])
                else: lines.append('[call] ' + m['tool_calls'][0]['function']['arguments']['command'][:400])
    (ROOT / 'PAIRS_REPORT.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps(counts, indent=2)); print('\n'.join(gaps))


if __name__ == '__main__':
    build()
