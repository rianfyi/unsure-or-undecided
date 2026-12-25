#!/usr/bin/env python3
"""Recompute aggregate-supported quantities without generated response rows."""
from pathlib import Path
from collections import defaultdict
import argparse, csv, hashlib, json, math, statistics

BASE=Path(__file__).resolve().parents[1]

def read_csv(path):
    with (BASE/path).open(newline='') as f:return list(csv.DictReader(f))

def write(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def crossed(out):
    from scipy.stats import t
    levels=read_csv('results/crossed_test/reb_s6/xf/derive_A/article_levels_A.csv')
    stored=read_csv('results/crossed_test/reb_s6/xf/derive_A/xf_A.csv')
    groups=defaultdict(list)
    for r in levels:groups[r['model'],r['quantity'],r['cell']].append(float(r['log_premium']))
    rows=[]
    for (model,quantity,cell),values in sorted(groups.items()):
        n=len(values);mean=statistics.mean(values)
        delta=float(t.ppf(.975,n-1))*statistics.stdev(values)/math.sqrt(n)
        result=dict(model=model,quantity=quantity,cell=cell,n=n,
                    point=math.exp(mean),lo=math.exp(mean-delta),hi=math.exp(mean+delta))
        ref=[r for r in stored if r['model']==model and r['quantity']==quantity and
             r['family']=='Premium' and r['input']=='premium' and r['numerator']==cell]
        assert len(ref)==1,(model,quantity,cell)
        for k in ['point','lo','hi']:
            assert math.isclose(result[k],float(ref[0][k]),rel_tol=1e-11,abs_tol=1e-11),(model,cell,k)
        rows.append(result)
    # Independent reconstruction from implementation B's article-level data.
    b=read_csv('results/crossed_test/reb_s6/xf/derive_B/article_level_B.csv')
    per=defaultdict(dict)
    for r in b:per[r['model'],r['metric'],r['article'],r['cell']][r['input']]=float(r['y'])
    bg=defaultdict(list)
    for (model,metric,article,cell),v in per.items():
        agree=math.log((math.exp(v['agree_1'])+math.exp(v['agree_2']))/2)
        bg[model,metric,cell].append(v['conflict']-agree)
    for key,v in groups.items():
        assert len(v)==len(bg[key])
        assert math.isclose(statistics.mean(v),statistics.mean(bg[key]),abs_tol=1e-12)
    write(out/'crossed_premiums.csv',rows)
    return {'reconstructed_premiums':len(rows),'independent_article_summary_agreement':True}

def transfer(out):
    source=json.loads((BASE/'results/rescoring/reb_s7/regrade_B/transfer_B.json').read_text())
    rows=[]
    for model,data in source.items():
        values=data['x3']['S']
        for key,label,scale in [('S1.C','settleable_pair_failure_difference_points','percent'),
                                ('S2.C','unsettl_cost_ratio','exp'),
                                ('S3.C','unsettl_conflict_percent','percent'),
                                ('S4.C','settleable_cost_ratio','exp')]:
            v=values[key]
            fn=(lambda x:100*x) if scale=='percent' else math.exp
            point=v.get('theta',v.get('mean'))
            lo=v.get('lb',v.get('lo'));hi=v.get('ub',v.get('hi'))
            if key=='S1.C' and v.get('deg') and 'ub_cp' in v:
                hi=v['ub_cp']
            rows.append(dict(model=model,quantity=label,point=fn(point),lo=fn(lo),hi=fn(hi),n=v['n']))
    write(out/'transfer_table.csv',rows)
    return {'table_quantities':len(rows),'source':'emphasis-normalised transfer estimates'}

def heldout(out):
    base=BASE/'results/held_out_test/reb_s8/xfam'
    rows=[]
    for name,model,suffix in [('prediction.json','nemo',''),('prediction_olmo.json','olmo','_olmo')]:
        raw=(base/name).read_bytes();expected=(base/(name+'.sha256')).read_text().split()[0]
        assert hashlib.sha256(raw).hexdigest()==expected
        pred=json.loads(raw);m=pred['models'][model];r=pred['rule']
        pays=(m['check_acc_settleable']>=r['check_acc_threshold_each_stratum'] and
              m['check_acc_unsettleable']>=r['check_acc_threshold_each_stratum'] and
              m['cost_ratio_N_over_E']>=r['cost_ratio_threshold'])
        calculated='PAYS' if pays else 'DOES NOT PAY'
        assert calculated==m['verdict']
        outcome={x['estimand']:x['est'] for x in read_csv('results/held_out_test/reb_s8/xfam/derive_partB_A/partB_A'+suffix+'.csv')}
        assert outcome['PRED_CORRECT'].lower()=='true'
        assert outcome['OBS']==calculated
        rows.append(dict(model=model,prediction=calculated,observed=outcome['OBS'],
                         settleable_failure_change_points=outcome['FAIL_DIFF'],prediction_sha256=expected))
    write(out/'held_out_predictions.csv',rows)
    return {'prediction_hashes_valid':2,'prediction_rule_recomputed':2,'matches_included_outcomes':2}

def label_free(out):
    values=json.loads((BASE/'results/label_free/reb_label_free/threshold.json').read_text())
    rows=[]
    for model,v in values.items():
        for name,p in [('s_star',v['p_star']),('s_25',.25),('s_50',.5)]:
            point=p*v['d'][0]+(1-p)*v['f'][0]
            assert math.isclose(point,v[name][0],abs_tol=1e-12)
            rows.append(dict(model=model,quantity=name,mixture_share=p,point=point))
    write(out/'label_free_points.csv',rows)
    return {'mixture_points_recomputed':len(rows),'intervals':'row-level paired bootstrap draws are excluded'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all',action='store_true',help='run all aggregate-supported calculations')
    p.add_argument('--out',type=Path,required=True,help='fresh output directory outside the supplement')
    a=p.parse_args()
    if a.out.exists():p.error('--out must be a fresh directory')
    if BASE==a.out.resolve() or BASE in a.out.resolve().parents:p.error('output must be outside the supplement')
    a.out.mkdir(parents=True)
    result={name:fn(a.out) for name,fn in [('crossed',crossed),('transfer',transfer),('heldout',heldout),('label_free',label_free)]}
    (a.out/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
