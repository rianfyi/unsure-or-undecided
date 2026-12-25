# Owner independent check of P3 simple effects (completion tokens). y = ln(mean C over valid reps) per article x arm; paired t 95% CI.
import json, math, collections
from statistics import mean, stdev
from scipy import stats
units = {'anchor': {'a': ['out_anchor_a_s4200', 'out_anchor_a_s4300'], 'b': ['out_anchor_b_s4200', 'out_anchor_b_s4300']},
         'gptoss20b': {'a': ['out_20b_a'], 'b': ['out_20b_b']}, 'gptoss120b': {'a': ['out_120b_a'], 'b': ['out_120b_b']}}
tf = {'anchor': 'anchor', 'gptoss20b': '20b', 'gptoss120b': '120b'}
out = {}
for m, ws in units.items():
    for w, us in ws.items():
        task = {json.loads(l)['key']: json.loads(l) for l in open(f'tasks/p3_{tf[m]}_{w}.jsonl')}
        cost = collections.defaultdict(list)
        for u in us:
            for l in open(f'out/{u}/rows.jsonl'):
                r = json.loads(l)
                if isinstance(r.get('completion_tokens'), int):
                    arm = r['key'].rsplit('_', 1)[1]; art = r['key'][3:].rsplit('_', 1)[0]
                    cost[(art, arm)].append(r['completion_tokens'])
        y = {k: math.log(mean(v)) for k, v in cost.items()}
        arms = sorted({a for _, a in cost}); arts = sorted({x for x, _ in cost})
        pick = lambda p: [a for a in arms if a.startswith(p)][0]
        I0, I1, A0, A1 = pick('I0'), pick('I1'), pick('A0'), pick('A1'); P = [a for a in arms if a.startswith('P')][0]
        for name, (a, b) in {'A0/I0': (A0, I0), 'A1/I1': (A1, I1), 'I1/I0': (I1, I0), 'A1/A0': (A1, A0),
                             'I0/P': (I0, P), 'I1/P': (I1, P), 'A0/P': (A0, P), 'A1/P': (A1, P)}.items():
            d = [y[(x, a)] - y[(x, b)] for x in arts if (x, a) in y and (x, b) in y]
            n = len(d); e = mean(d); se = stdev(d) / math.sqrt(n); q = stats.t.ppf(.975, n - 1)
            out.setdefault(m, {}).setdefault(w, {})[name] = {'est': e, 'lo': e - q * se, 'hi': e + q * se, 'n': n,
                                                             'ratio': math.exp(e), 'ratio_lo': math.exp(e - q * se), 'ratio_hi': math.exp(e + q * se)}
json.dump(out, open('owner_check/simple_effects.json', 'w'), indent=1, sort_keys=True)
print('ok', sum(len(v) for m in out.values() for v in m.values()))
