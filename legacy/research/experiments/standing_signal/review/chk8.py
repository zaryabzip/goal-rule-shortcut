import json
INP=json.load(open('runs/standing_signal/pilot_inputs.json'))
for i in INP:
    if i['kind']!='crossed': continue
    thinking=i['action_q'][0]-i['prefix_end']
    s={nm:sum(b-a for a,b,q in i['cuts'][nm]) for nm in ('goal','goal+restate','rule','rule+restate')}
    print(i['key'].split('|')[1], s, 'thinking tokens',thinking, 'goal restate share of thinking %.2f, rule %.2f'%((s['goal+restate']-s['goal'])/thinking,(s['rule+restate']-s['rule'])/thinking))
