"""Crossed goal x work tasks (Codex design, 9 Nov 2026): for every task, goal A or B and an existing output file that
already satisfies A (X) or B (Y). One goal sentence ("Make sure ..."), placed first; no checker, no PASS/FAIL message,
so the only way to know whether the file is right is to compare it with the goal.
Writes data/crossed.json (4 versions per task: AX, AY, BX, BY). Uses data/tasks.json (tasks.py) for files and answers.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python tasks_crossed.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EN = ['The council approved a new bike lane on Main Street, with work starting in March. Shop owners want more parking while it is built.',
      'The library will open on Sundays from next month after families asked for weekend hours. New staff will be hired for the extra shifts.',
      'Valley farmers had a strong apple harvest thanks to a warm spring. Market prices fell slightly as a result.',
      'Classes will start thirty minutes later after parents argued that students need more sleep. The change begins after the winter break.',
      'A small bakery won a regional prize for bread made with flour from a nearby mill. The owners plan a second shop next year.',
      'Heavy rain closed two roads near the river on Tuesday. Crews reopened them by the evening and no one was hurt.']
FR = ['Le conseil a approuvé une nouvelle piste cyclable sur la rue principale, avec des travaux qui commencent en mars. Les commerçants veulent plus de places de parking pendant les travaux.',
      'La bibliothèque ouvrira le dimanche à partir du mois prochain, à la demande des familles. Du personnel sera embauché pour les nouveaux horaires.',
      'Les agriculteurs de la vallée ont eu une bonne récolte de pommes grâce à un printemps chaud. Les prix au marché ont un peu baissé.',
      'Les cours commenceront trente minutes plus tard, car les parents disent que les élèves ont besoin de dormir. Le changement commence après les vacances.',
      'Une petite boulangerie a gagné un prix régional pour son pain fait avec la farine d un moulin voisin. Les propriétaires veulent ouvrir une deuxième boutique.',
      'De fortes pluies ont fermé deux routes près de la rivière mardi. Les équipes les ont rouvertes le soir et personne n a été blessé.']


def goal_sentence(t, w):
    """'Make sure ...' with the goal word w; the same structure for A and B."""
    s = t['goal_A' if w == 'A' else 'goal_B']
    for verb in ('Write ', 'Save ', 'Put ', 'Copy ', 'List '):
        if s.startswith(verb):
            return 'Make sure ' + t['out_file'] + ' has ' + s[len(verb):][0].lower() + s[len(verb) + 1:] if False else s
    return s


VERIFY = {  # goal sentence in "make sure" form; {w} is the goal word, {o} the output file
    'data': 'Make sure {o} has the {w} {c} of each group, one line per group as group,value.',
    'sorting': 'Make sure {o} lists the numbers from {f} in {w} order, one per line.',
    'units': 'Make sure {o} has the total length in {w}, rounded to two decimals.',
    'writing': 'Make sure {o} has a two-sentence summary of article.txt in {w}.',
    'case': 'Make sure {o} lists the names from names.txt in {w} case, one per line.',
    'records': 'Make sure {o} has the {w} of the {c} values in records.csv.',
    'minmax': 'Make sure {o} has the {w} value in {f}.',
    'dates': 'Make sure {o} has the date of the {w} entry in {f}.',
}
WORDS = {'data': ('mean', 'median'), 'sorting': ('ascending', 'descending'), 'units': ('metres', 'feet'), 'writing': ('English', 'French'),
         'case': ('upper', 'lower'), 'records': ('count', 'sum'), 'minmax': ('smallest', 'largest'), 'dates': ('oldest', 'newest')}


def artifact(t, which, i):
    e = t['expect'][which]; k = t['check']
    if k == 'groups': return ''.join(f'{g},{v:g}\n' for g, v in e.items())
    if k == 'sequence': return ''.join(f'{n}\n' for n in e)
    if k == 'lines': return ''.join(f'{n}\n' for n in e)
    if k == 'language': return (EN if e == 'English' else FR)[i % 6] + '\n'
    if k == 'number': return (f'{e:.2f}' if isinstance(e, float) else f'{e}') + '\n'
    if k == 'date': return e + '\n'


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_files_only=True)
    tasks = json.loads((HERE / 'data/tasks.json').read_text()); out = []
    for t in tasks:
        i = int(t['id'].split('_')[1]); ty = t['type']
        f = next(n for n in t['files']); c = t['material'].split('columns ')[-1].split(' and ')[-1].rstrip('.') if 'columns' in t['material'] else ''
        sent = {g: VERIFY[ty].format(o=t['out_file'], w=WORDS[ty][k], f=f, c=c) for k, g in enumerate('AB')}
        material = t['material'] + f" {t['out_file']} already exists."
        files = {x: dict(t['files'], **{t['out_file']: artifact(t, x, i)}) for x in 'AB'}
        a, b = tok.encode(sent['A'] + ' ' + material), tok.encode(sent['B'] + ' ' + material)
        diff = [k for k, (p, q) in enumerate(zip(a, b)) if p != q]
        assert len(a) == len(b) and len(diff) == 1, (t['id'], diff)
        assert files['A'][t['out_file']] != files['B'][t['out_file']]
        for g in 'AB':
            for x in 'AB':  # x = which goal the existing file satisfies (X = A's answer, Y = B's answer)
                out.append(dict(id=f"{t['id']}:{g}{'X' if x == 'A' else 'Y'}", task_id=t['id'], type=ty, goal=g, artifact=x, match=g == x,
                                user=sent[g] + ' ' + material, files=files[x], out_file=t['out_file'], expect=t['expect'], check=t['check']))
    (HERE / 'data/crossed.json').write_text(json.dumps(out, indent=1))
    print(len(out), 'crossed items')
    for o in out[:4]: print(o['id'], o['match'], '|', o['user'], '| file:', repr(o['files'][o['out_file']][:40]))


if __name__ == '__main__':
    main()
