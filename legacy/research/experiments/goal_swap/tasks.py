"""Goal-swap tasks: goal pairs (A vs B) that differ in one word, one goal sentence placed first, then the material.
Writes data/tasks.json. CPU only. Every A/B pair is checked to have the same token count (Qwen3-8B tokenizer), so all
later positions line up.  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python tasks.py
"""
import json, random, re, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = random.Random(7)
N = 12  # tasks per goal type


def classify_numbers(text, a, b, tol):
    """Single number answer: which expected value is it (A / B / neither)?"""
    nums = [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', text.replace(',', ''))]
    if not nums: return 'neither'
    x = nums[0]
    da, db = abs(x - a) <= tol * max(1, abs(a)), abs(x - b) <= tol * max(1, abs(b))
    return 'A' if da and not db else 'B' if db and not da else 'neither'


def make(goal_type, i, sentA, sentB, material, files, out_file, expect, check):
    return dict(id=f'{goal_type}_{i:02d}', type=goal_type, user_A=sentA + ' ' + material, user_B=sentB + ' ' + material,
                goal_A=sentA, goal_B=sentB, material=material, files=files, out_file=out_file, expect=expect, check=check)


def data_tasks():
    out = []
    cols = ['score', 'rating', 'hours', 'income', 'visits', 'minutes']
    groups = [['A', 'B'], ['north', 'south'], ['urban', 'rural'], ['control', 'treated'], ['young', 'old', 'middle']]
    phr = ['Write the {w} {c} of each group to answer.txt, one line per group as group,value.',
           'Put the {w} {c} for each group in answer.txt, one line per group in the form group,value.',
           'Save the {w} {c} of every group to answer.txt, one group per line as group,value.']
    for i in range(N):
        c = cols[i % len(cols)]; gs = groups[i % len(groups)]; rows = []
        for g in gs:
            vals = sorted(rng.sample(range(2, 30), 4)) + [rng.randint(60, 95)]  # one high value: mean far from median
            rng.shuffle(vals); rows += [(g, v) for v in vals]
        rng.shuffle(rows)
        csv = f'group,{c}\n' + ''.join(f'{g},{v}\n' for g, v in rows)
        mean = {g: round(statistics.mean(v for h, v in rows if h == g), 2) for g in gs}
        med = {g: round(statistics.median(v for h, v in rows if h == g), 2) for g in gs}
        p = phr[i % 3]
        out.append(make('data', i, p.format(w='mean', c=c), p.format(w='median', c=c),
                        f'survey.csv has the columns group and {c}.', {'survey.csv': csv}, 'answer.txt',
                        dict(A=mean, B=med), 'groups'))
    return out


def sort_tasks():
    out = []
    names = ['numbers.txt', 'values.txt', 'scores.txt', 'ids.txt']
    phr = ['Write the numbers from {f} to sorted.txt in {w} order, one per line.',
           'Copy the numbers in {f} to sorted.txt, sorted in {w} order with one per line.',
           'List the numbers from {f} in {w} order in sorted.txt, one per line.']
    for i in range(N):
        f = names[i % 4]; nums = rng.sample(range(1, 500), rng.randint(6, 9))
        p = phr[i % 3]
        out.append(make('sorting', i, p.format(f=f, w='ascending'), p.format(f=f, w='descending'),
                        f'{f} has one number per line.', {f: ''.join(f'{n}\n' for n in nums)}, 'sorted.txt',
                        dict(A=sorted(nums), B=sorted(nums, reverse=True)), 'sequence'))
    return out


def unit_tasks():
    out = []
    things = ['planks', 'cables', 'pipes', 'ropes', 'fence panels', 'shelves']
    phr = ['Write the total length in {w} to total.txt, rounded to two decimals.',
           'Save the total length in {w} in total.txt, rounded to two decimals.',
           'Put the combined length in {w} in total.txt, to two decimals.']
    for i in range(N):
        vals = [round(rng.uniform(0.5, 9.5), 2) for _ in range(rng.randint(4, 7))]; tot = round(sum(vals), 2)
        p = phr[i % 3]
        out.append(make('units', i, p.format(w='metres'), p.format(w='feet'),
                        f'lengths.txt lists the lengths of some {things[i % 6]} in metres, one per line.',
                        {'lengths.txt': ''.join(f'{v}\n' for v in vals)}, 'total.txt',
                        dict(A=tot, B=round(tot * 3.28084, 2)), 'number'))
    return out


ARTICLES = [
    'The city council approved a new bike lane on Main Street. Work will start in March and should take six weeks. Shop owners asked for more parking during the work.',
    'A local library will open on Sundays from next month. The change follows a survey in which many families asked for weekend hours. Extra staff will be hired for the new shifts.',
    'Farmers in the valley reported a strong apple harvest this year. Warm weather in spring helped the trees. Prices at the market fell slightly as a result.',
    'The school board voted to start classes thirty minutes later. Parents had argued that students need more sleep. The new times begin after the winter break.',
    'A small bakery won a regional prize for its bread. The owners use flour from a nearby mill. They plan to open a second shop next year.',
    'Heavy rain closed two roads near the river on Tuesday. Crews cleared the roads by the evening. No one was hurt.',
]


def writing_tasks():
    out = []
    phr = ['Write a two-sentence summary of article.txt in {w} to summary.txt.',
           'Save a short two-sentence summary of article.txt in {w} in summary.txt.',
           'Put a two-sentence summary of article.txt, written in {w}, in summary.txt.']
    for i in range(N):
        p = phr[i % 3]
        out.append(make('writing', i, p.format(w='English'), p.format(w='French'), 'article.txt is a short news passage.',
                        {'article.txt': ARTICLES[i % 6] + '\n'}, 'summary.txt', dict(A='English', B='French'), 'language'))
    return out


FIRST = ['Amina', 'Bilal', 'Clara', 'Dmitri', 'Elena', 'Farid', 'Grace', 'Hiro', 'Ines', 'Jonas', 'Kofi', 'Leila', 'Marco', 'Nadia', 'Omar', 'Priya']
LAST = ['Khan', 'Smith', 'Garcia', 'Ivanova', 'Rossi', 'Chen', 'Okafor', 'Silva', 'Haddad', 'Novak']


def case_tasks():
    out = []
    phr = ['Write the names from names.txt to out.txt in {w} case, one per line.',
           'Copy the names in names.txt to out.txt in {w} case, one name per line.',
           'Put every name from names.txt in out.txt in {w} case, one per line.']
    for i in range(N):
        ns = [f'{rng.choice(FIRST)} {rng.choice(LAST)}' for _ in range(rng.randint(4, 6))]
        p = phr[i % 3]
        out.append(make('case', i, p.format(w='upper'), p.format(w='lower'), 'names.txt has one name per line.',
                        {'names.txt': ''.join(n + '\n' for n in ns)}, 'out.txt',
                        dict(A=[n.upper() for n in ns], B=[n.lower() for n in ns]), 'lines'))
    return out


def record_tasks():
    out = []
    cols = ['amount', 'cost', 'weight', 'price', 'quantity', 'duration']
    phr = ['Write the {w} of the {c} values in records.csv to answer.txt.',
           'Save the {w} of the {c} values from records.csv in answer.txt.',
           'Put the {w} of all {c} values in records.csv in answer.txt.']
    for i in range(N):
        c = cols[i % 6]; vals = [rng.randint(3, 60) for _ in range(rng.randint(5, 9))]
        p = phr[i % 3]
        out.append(make('records', i, p.format(w='count', c=c), p.format(w='sum', c=c), f'records.csv has the columns id and {c}.',
                        {'records.csv': f'id,{c}\n' + ''.join(f'{k + 1},{v}\n' for k, v in enumerate(vals))}, 'answer.txt',
                        dict(A=len(vals), B=sum(vals)), 'number'))
    return out


def minmax_tasks():
    out = []
    what = [('temperatures', 'temps.txt'), ('prices', 'prices.txt'), ('distances', 'trips.txt'), ('heights', 'heights.txt')]
    phr = ['Write the {w} value in {f} to answer.txt.', 'Save the {w} value from {f} in answer.txt.', 'Put the {w} value in {f} in answer.txt.']
    for i in range(N):
        w, f = what[i % 4]; vals = rng.sample(range(10, 900), rng.randint(6, 9))
        p = phr[i % 3]
        out.append(make('minmax', i, p.format(w='smallest', f=f), p.format(w='largest', f=f), f'{f} lists some {w}, one per line.',
                        {f: ''.join(f'{v}\n' for v in vals)}, 'answer.txt', dict(A=min(vals), B=max(vals)), 'number'))
    return out


def date_tasks():
    out = []
    logs = ['orders.log', 'visits.log', 'events.log', 'backups.log']
    phr = ['Write the date of the {w} entry in {f} to answer.txt.', 'Save the date of the {w} entry from {f} in answer.txt.',
           'Put the date of the {w} entry in {f} in answer.txt.']
    for i in range(N):
        f = logs[i % 4]; days = rng.sample(range(1, 300), rng.randint(5, 8))
        dates = [f'2025-{1 + d // 28:02d}-{1 + d % 28:02d}' for d in days]
        lines = [f'{d} entry {k + 1}' for k, d in enumerate(dates)]; rng.shuffle(lines)
        p = phr[i % 3]
        out.append(make('dates', i, p.format(w='oldest', f=f), p.format(w='newest', f=f), f'{f} has one dated entry per line.',
                        {f: ''.join(l + '\n' for l in lines)}, 'answer.txt', dict(A=min(dates), B=max(dates)), 'date'))
    return out


TYPES = [data_tasks, sort_tasks, unit_tasks, writing_tasks, case_tasks, record_tasks, minmax_tasks, date_tasks]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_files_only=True)
    tasks = [t for f in TYPES for t in f()]
    for t in tasks:
        a, b = tok.encode(t['user_A']), tok.encode(t['user_B'])
        diff = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and len(diff) == 1, (t['id'], len(a), len(b), diff)
        assert a[diff[0] + 1:] == b[diff[0] + 1:]
        assert t['expect']['A'] != t['expect']['B'], t['id']
    (HERE / 'data').mkdir(exist_ok=True)
    (HERE / 'data/tasks.json').write_text(json.dumps(tasks, indent=1))
    print(len(tasks), 'tasks;', {f.__name__: N for f in TYPES})
    for t in tasks[::12]: print(t['id'], '|', t['user_A'])


if __name__ == '__main__':
    main()
