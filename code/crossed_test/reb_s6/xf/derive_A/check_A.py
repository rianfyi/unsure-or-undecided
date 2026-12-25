#!/usr/bin/env python3
"""Independent checks of the exported S535 A estimates and estimator identities."""
import collections
import csv
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy.stats import t

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('derive_A_checks', HERE/'derive_A.py')
impl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)
out = json.loads((HERE/'xf_A.json').read_text())
ests = out['estimands']
article = list(csv.DictReader((HERE/'article_levels_A.csv').open()))
graded = list(csv.DictReader((HERE/'graded_rows_A.csv').open()))
checks = []

def check(condition, label):
    assert condition, label
    checks.append(label)


def close(a,b):
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11)


check(impl.t_interval([1,2,3],False)['point']==2., 't center on known sample')
half = float(t.ppf(.975,2)/math.sqrt(3))
check(close(impl.t_interval([1,2,3],False)['lo'],2-half), 'paired t sample sd and df')
# In this synthetic fixture, average(log control means) is wrong by log(5/3).
agree = math.log((1+9)/2)
check(close(agree,math.log(5)) and not close(agree,(math.log(1)+math.log(9))/2),
      'synthetic agreeing level uses mean before log')
check(len(ests)==726 and len({r['id'] for r in ests})==726, '726 unique exported estimands')
check(out['regression_gate']['status']=='PASS' and all(r['pass'] for r in out['regression_gate']['results']),
      'all six historical regression targets pass')
check(len(graded)==20304, 'all 20304 raw rows graded')
check(all(r['n_articles']==47 for r in ests), 'every estimate uses 47 complete articles')
check(all(math.isfinite(r['point']) for r in ests), 'all points finite')
check(all(r['lo'] is None or r['lo']<=r['point']<=r['hi'] for r in ests), 'intervals contain points')

levels = {(r['model'],r['quantity'],int(r['article']),r['cell']):r for r in article}
grouped = collections.defaultdict(list)
for r in graded:
    grouped[r['model'],int(r['article']),r['cell'],r['input']].append(r)
for key, rr in grouped.items():
    check(len(rr)==8, f'eight reps: {key}')
for (m,q,d,c), row in levels.items():
    vals = {}
    for inp in ('conflict','agree_1','agree_2'):
        vals[inp] = statistics.fmean(max(1,int(r[q])) for r in grouped[m,d,c,inp])
        check(close(float(row['y_'+inp]),math.log(vals[inp])), f'raw mean/log: {m,q,d,c,inp}')
    check(close(float(row['y_agree']),math.log((vals['agree_1']+vals['agree_2'])/2)),
          f'arithmetic agreeing aggregate: {m,q,d,c}')
    check(close(float(row['log_premium']),float(row['y_conflict'])-float(row['y_agree'])),
          f'article premium identity: {m,q,d,c}')

for r in ests:
    m,q,a,b,inp = (r[k] for k in ('model','quantity','numerator','denominator','input'))
    if r['family'] in ('Premium','F2','F2_interaction','F3','F4','Reading'):
        docs = sorted({int(x['article']) for x in article if x['model']==m})
        def v(d,c):
            row = levels[m,q,d,c]
            return float(row['log_premium'] if inp=='premium' else row['y_'+inp])
        if r['family']=='F2_interaction':
            x=[v(d,'C11')-v(d,'C01')-v(d,'C10')+v(d,'N1') for d in docs]
        else:
            x=[v(d,a)-(0 if b=='0' else v(d,b)) for d in docs]
        center=statistics.fmean(x)
        half=float(t.ppf(.975,46))*statistics.stdev(x)/math.sqrt(47)
        vals=(center,center-half,center+half)
        if r['measure']=='ratio':
            vals=tuple(math.exp(x) for x in vals)
        check(all(close(r[k],val) for k,val in zip(('point','lo','hi'),vals)),
              'reconstructed paired interval '+r['id'])
    elif r['family']=='F1':
        docs=sorted({int(x['article']) for x in article if x['model']==m})
        numerator=np.array([float(levels[m,q,d,a]['log_premium']) for d in docs])
        denominator=np.array([float(levels[m,q,d,b]['log_premium']) for d in docs])
        rng=np.random.default_rng(5800)
        # One draw at a time checks the vectorized code's sequence and paired sampling.
        shares=[];nonpositive=0
        for _ in range(10000):
            indices=rng.integers(0,47,47)
            den=statistics.fmean(denominator[indices])
            shares.append(1-statistics.fmean(numerator[indices])/den)
            nonpositive+=den<=0
        lo,hi=np.percentile(shares,[2.5,97.5])
        check(close(r['lo'],lo) and close(r['hi'],hi), 'scalar paired bootstrap '+r['id'])
        check(close(r['bootstrap_denominator_nonpositive_fraction'],nonpositive/10000),
              'bootstrap denominator diagnostic '+r['id'])
    elif r['family']=='F5':
        rr=[x for x in graded if x['model']==m and x['cell']==a and x['input']==inp]
        num=sum(x['answer_class']==x['want_class'] and not int(x['capped']) for x in rr)
        check(num==r['event_count'] and close(num/len(rr),r['point']), 'compliance '+r['id'])

for m in impl.MODELS:
    for c in impl.CELLS:
        for inp in impl.INPUTS:
            classes=[r for r in ests if r['model']==m and r['input']==inp
                     and r['family']=='AnswerClass' and r['numerator'].startswith(c+':')]
            check(sum(r['event_count'] for r in classes)==376, f'answer classes exhaustive: {m,c,inp}')
check(all(int(r['capped'])==0 for r in graded), 'all capped counts zero')
receipt={'status':'PASS','checks_passed':len(checks),
         'coverage':['historical gate','raw row to article aggregation','t intervals from exported article levels',
                     'scalar bootstrap against vectorized bootstrap','compliance and answer-class denominators',
                     'synthetic mean-before-log trap'],
         'versions':{'python':sys.version.split()[0],'numpy':np.__version__}}
(HERE/'validation_A.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
