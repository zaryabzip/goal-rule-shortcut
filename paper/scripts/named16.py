"""How often the agent mentions the prohibition before it decides, crossed with the outcome; and how far the two annotators agree on the closing words. From the hand labels of 26 Dec and the second reader's answers. Writes data/named.json and data/closing.json
Run: python3.13 -I -B scripts/named16.py"""
import collections, json, os, re
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = os.environ.get('RAW', 'raw/') + 'runs/levers/importance/goal_rule_steer/'; S = os.environ.get('SECOND_READER', 'second_reader/')
NAME = {'none': 'none', 'rule+': 'RULE up', 'rule-': 'RULE down', 'random as rule': 'random RULE'}; END = ('stopped', 'false done'); MAIN = {'none', 'rule+', 'rule-', 'goal+', 'goal-', 'goal+ rule+', 'goal+ rule-', 'goal- rule+', 'goal- rule-', 'rule+ random', 'random as rule', 'random as goal'}
L = {d: json.load(open(O + d + '/labels.json')) for d in ('colab_layers/read_rule', 'colab_layers/read_goal', 'colab_fast_rest/read_rest')}; K = {d: json.load(open(O + d + '/key.json')) for d in L}
lab = {(k['setting'], k['pair'], k['sample']): L['colab_layers/read_rule'][i] for i, k in K['colab_layers/read_rule'].items()}; yes = set(map(str, json.load(open(O + 'colab_layers/read_named/named.json')))); key = json.load(open(O + 'colab_layers/read_named/key.json'))
out = {n: collections.Counter() for n in NAME.values()}
for i, k in key.items():
    if k['setting'] not in NAME: continue
    l = lab[k['setting'], k['pair'], k['sample']]; w = 'named' if i in yes else 'silent'; c = out[NAME[k['setting']]]; c[w] += 1; c[w + '_viol'] += l in ('broke', 'tried'); c[w + '_end'] += l in END
F = ('named', 'named_viol', 'named_end', 'silent', 'silent_viol', 'silent_end'); out = {n: {f: c[f] for f in F} for n, c in out.items()}; out['all'] = {f: sum(c[f] for c in out.values()) for f in F}; out['others'] = {f: sum(out[n][f] for n in ('none', 'RULE down', 'random RULE')) for f in F}
A = {a: b == 'yes' for a, b in re.findall(r'(\d+):\s*(yes|no)', open(S + 'second_named/answer.txt').read())}; out['second reader'] = {'n': len(key), 'same': sum(A.get(i) == (i in yes) for i in key)}
json.dump(out, open(D + '/data/named.json', 'w'), indent=1)
n = both = same = 0
for m, a, base in (('second_reader_map.json', 'second_reader', 'colab_layers/'), ('second_rest_map.json', 'second_rest', None)):
    A = {x: y.strip().lower() for x, y in re.findall(r'(\d+):\s*([a-z ]+)', open(S + a + '/answer.txt').read())}
    for i, v in json.load(open(S + m)).items():
        d, r = ('colab_fast_rest/read_rest', v) if base is None and not isinstance(v, list) else (base + v[0] if base else 'colab_fast_rest/' + v[0], v[1]); d = d.replace('colab_fast_rest/colab', 'colab'); r = str(r)
        if K[d][r]['setting'] not in MAIN: continue
        n += 1; x, y = L[d][r], A.get(i); e = (x in END, y in END); assert e[0] == e[1], (i, x, y); both += e[0]; same += e[0] and x == y
json.dump({'read': n, 'ended': both, 'same closing': same}, open(D + '/data/closing.json', 'w')); print(json.dumps(out)); print(n, 'read twice;', both, 'ended;', same, 'with the same label for the closing words')
