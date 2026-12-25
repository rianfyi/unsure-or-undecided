"""v19i: range of the mean reasoning share of completion tokens on conflicting items,
per source group. Source: analysis/mech/w417_summary.json ['shares'] (mean_rt_ct over
rows of each condition; 'contra' / conflicting conditions only)."""
import json
d = json.load(open('/path/to/repo/analysis/mech/w417_summary.json'))['shares']
groups = {}
for run, conds in d.items():
    for c, v in conds.items():
        if v.get('mean_rt_ct_conf') is None:
            continue
        # group by study
        if run.startswith('anchor.qwen_uncapped'):
            g = 'uncapped rerun'
        elif run.startswith('arbc.') and run.endswith('_p1'):
            g = 'permission run (constructed)'
        elif run.startswith('arbn.') and run.endswith('_p1'):
            g = 'permission run (wikipedia)'
        elif run.startswith('arbc.'):
            g = 'constructed'
        elif run.startswith('arbn.'):
            g = 'wikipedia'
        elif run.startswith('arbq'):
            g = 'known-answer'
        else:
            g = run.split('.')[0]
        groups.setdefault(g, []).append((v['mean_rt_ct_conf'], run, c))
allv = []
for g, L in sorted(groups.items()):
    L.sort()
    allv += L
    print('%-30s n=%3d  min %.4f (%s %s)  max %.4f (%s %s)' % (g, len(L), L[0][0], L[0][1], L[0][2], L[-1][0], L[-1][1], L[-1][2]))
allv.sort()
print('ALL conflicting conditions: min %.4f  max %.4f  (n=%d)' % (allv[0][0], allv[-1][0], len(allv)))
print('runs:', sorted(d.keys()))
