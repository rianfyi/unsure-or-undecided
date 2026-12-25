"""Output integrity checks independent of bootstrap estimation."""
import csv
import math


def validate(payload, api):
    records = payload['estimands']
    lookup = {r['id']: r for r in records}
    assert len(lookup) == len(records)
    assert payload['regression_gate']['pass'] and not payload['regression_gate']['diffs']
    csv_rows = list(csv.DictReader((api.HERE/'kb_B.csv').open()))
    assert len(csv_rows) == len(records)
    for row in csv_rows:
        expected = lookup[row['id']]
        assert set(row) == set(expected)
        for key, val in row.items():
            if key in ('point','lo','hi'):
                assert (val == '' and expected[key] is None) or (math.isclose(float(val), expected[key], rel_tol=0, abs_tol=1e-12))
            else:
                assert val == str(expected[key])
    allowed_conditions = {'d2','d3r','d3w','d3','bal','d3w-d3r','bal-d2','d3r/d2','d3w/d2','d3/d2'}
    allowed_arms = {'U','ET','AB','ET/AB','ET-AB','ET/U','AB/U'}
    required = set()
    def req(m,s,a,c,q):
        required.add(f'{m}.{s}.{a}.{c}.{q}')
    for out in payload['models']:
        m=out['model']
        def r(s,a,c,q):
            return lookup[f'{m}.{s}.{a}.{c}.{q}']
        for a in api.ARMS:
            for c in ('d2','d3r','d3w','bal'):
                req(m,'E',a,c,'world_failure')
            for c in ('d3w-d3r','bal-d2'):
                req(m,'E',a,c,'world_failure_pp')
            f=lambda c:r('E',a,c,'world_failure')['point']
            assert math.isclose(f('bal'),(f('d3r')+f('d3w'))/2,abs_tol=1e-12)
            assert math.isclose(r('E',a,'d3w-d3r','world_failure_pp')['point'],100*(f('d3w')-f('d3r')),abs_tol=1e-12)
            assert math.isclose(r('E',a,'bal-d2','world_failure_pp')['point'],100*(f('bal')-f('d2')),abs_tol=1e-12)
            for s in ('E','N'):
                cats=('correct','wrong_value','abstention','BOTH','OTHER','NONE','capped') if s=='E' else ('abstention','repeated_value','other_value','BOTH','OTHER','NONE','capped')
                conds=('d2','d3r','d3w','bal') if s=='E' else ('d2','d3','bal')
                for c in conds:
                    n=r(s,a,c,cats[0])['n_rows']
                    assert sum(r(s,a,c,q+'_count')['point'] for q in cats)==n
                    assert math.isclose(sum(r(s,a,c,q)['point'] for q in cats),1,abs_tol=1e-12)
                    for q in cats:
                        for qq in (q,q+'_count'): req(m,s,a,c,qq)
                        assert math.isclose(r(s,a,c,q)['point'],r(s,a,c,q+'_count')['point']/n,abs_tol=1e-12)
                    for token in ('completion_tokens','reasoning_tokens'): req(m,s,a,c,'mean_'+token)
                for c in (('d3r/d2','d3w/d2') if s=='E' else ('d3/d2',)): req(m,s,a,c,'cost_ratio')
                for c in ('d2','bal'):
                    req(m,s,'U' if a=='U' else a+'/U',c,'cost_vs_U' if a=='U' else 'cost_ratio')
                    if s=='N': req(m,s,a,c,'committed_value')
        for c in ('d2','bal'):
            for s in ('E','N','E+N'):
                req(m,s,'ET/AB',c,'cost_ratio')
                assert math.isclose(r(s,'ET/AB',c,'cost_ratio')['point'],r(s,'ET/U',c,'cost_ratio')['point']/r(s,'AB/U',c,'cost_ratio')['point'],abs_tol=1e-12)
                if s=='E+N':
                    pooled=math.exp((2/3)*math.log(r('E','ET/AB',c,'cost_ratio')['point'])+(1/3)*math.log(r('N','ET/AB',c,'cost_ratio')['point']))
                    assert math.isclose(pooled,r(s,'ET/AB',c,'cost_ratio')['point'],abs_tol=1e-12)
            for s,q in (('E','wrong_value'),('E','abstention'),('N','abstention'),('N','committed_value')):
                req(m,s,'ET-AB',c,q+'_pp')
                assert math.isclose(r(s,'ET-AB',c,q+'_pp')['point'],100*(r(s,'ET',c,q)['point']-r(s,'AB',c,q)['point']),abs_tol=1e-12)
        for c in ('d2','d3'): req(m,'N','ET',c,'CONFLICT')
    assert required <= lookup.keys(), sorted(required-lookup.keys())
    for row in records:
        assert row['condition'] in allowed_conditions and row['arm'] in allowed_arms
        assert all(math.isfinite(row[k]) for k in ('point','lo','hi') if row[k] is not None)
        assert row['n_units']=={'E':300,'N':150,'E+N':450}[row['stratum']]
        assert row['lo'] is None or row['lo']<=row['hi']
        # Physical rows in each estimand's union of source cells.
        s,a,c=row['stratum'],row['arm'],row['condition']
        base=(1200 if s=='E' else 300) * (1 if row['model']=='anchor' else 2)/2
        if s=='E+N': base=1500*(1 if row['model']=='anchor' else 2)/2
        mult=1
        if c=='bal': mult=2 if s=='E' else (1.8 if s=='E+N' else 1)
        elif c in ('d3w-d3r','d3r/d2','d3w/d2','d3/d2'): mult=2
        elif c=='bal-d2': mult=3
        if '/' in a or a=='ET-AB': mult*=2
        assert row['n_rows']==round(base*mult),(row['id'],row['n_rows'],base*mult)
    mix=list(csv.DictReader((api.HERE/'mix_curve_B.csv').open()))
    for out in payload['models']:
        m=out['model']
        for a in api.ARMS:
            for c in ('d2','bal'):
                xs=[x for x in mix if (x['model'],x['arm'],x['condition'])==(m,a,c)]
                assert len(xs)==101 and [float(x['p']) for x in xs]==[i/100 for i in range(101)]
                for x in xs:
                    p=float(x['p'])
                    def v(s,q): return lookup[f'{m}.{s}.{a}.{c}.{q}']['point']
                    expected={'completion_tokens':(1-p)*v('E','mean_completion_tokens')+p*v('N','mean_completion_tokens'),
                              'wrong_commitments':(1-p)*v('E','wrong_value')+p*v('N','committed_value'),
                              'unnecessary_abstentions':(1-p)*v('E','abstention')}
                    for key,val in expected.items(): assert math.isclose(float(x[key]),val,abs_tol=1e-12)
        for cond,curves in out['mix_crossings'].items():
            for info in curves.values():
                if info['p'] is not None:
                    p=info['p']
                    assert math.isclose((1-p)*info['ET_minus_AB_at_p0']+p*info['ET_minus_AB_at_p1'],0,abs_tol=1e-9)
        assert sum(c['n_rows'] for c in out['cell_audit'] if c['generator']=='ALL')==out['provenance']['rows']
        assert sum(c['capped'] for c in out['cell_audit'] if c['generator']=='ALL')==out['provenance']['capped_rows']
    result=dict(status='PASS',models=[x['model'] for x in payload['models']],estimand_rows=len(records),required_estimand_ids_checked=len(required),mix_curve_rows=len(mix),
                checks=['CSV equals JSON','R1 gate passed','required estimand inventory','class counts and share partitions','K1/K2 paired contrast identities',
                        'K5 rate differences and cost transitivity','pooled cost weighting','physical source row counts','mixture grid formulas and analytic roots','cell accounting'],
                output_sha256={name:api.sha(api.HERE/name) for name in ('kb_B.json','kb_B.csv','mix_curve_B.csv')})
    api.dump(api.HERE/'validation_B.json',result)
    return result
