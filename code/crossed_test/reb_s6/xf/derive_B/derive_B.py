"""S535 Implementation B: frozen S532 analysis, independently implemented."""
import sys
sys.dont_write_bytecode = True
from collections import Counter, defaultdict
import csv
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import scipy
from regression_B import ROOT, HERE, paired_t, sha, records, main as regression_gate
from verify_B import MODELS, CELLS, INPUTS, NEUTRAL, task_fields, verify_all

METRICS = ('completion_tokens', 'reasoning_tokens')
CLASSES = ('a1','a2','both','neither','conflict','none')
FIELDS = ('id','model','input','quantity','numerator','denominator','n_articles','n_rows','point','lo','hi')
F2 = (('C10','N1'),('C11','C01'),('C01','N1'),('C11','C10'))
F3 = (('C01','C10'),('C11','C01'),('C11','C10'),('C10','N1'),('C01','N1'),('C11','N2'))
F4 = (('N2','N1'),('N1','U'))
F1 = (('decision_alone','C10','N1'),('claim_alone','C01','N1'),('both','C11','N2'),
      ('decision_alone','C10','U'),('claim_alone','C01','U'),('both','C11','U'))

def load_grade():
    path = ROOT/'analysis/p3/derive_A/derive_p3_A.py'
    spec = importlib.util.spec_from_file_location('s535_B_frozen_grade_only', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, {str(path.relative_to(ROOT)):sha(path), **mod.file_shas()}

def capped(row):
    return row['finish_reason'] == 'length' or row['completion_tokens'] >= 126976

def main():
    regression = regression_gate()
    verification, loaded = verify_all()
    grade, grader_hashes = load_grade()
    estimates, article_rows, graded_rows = [], [], []
    article_vectors = {}
    for model in MODELS:
        tasks, rows = loaded[model]
        task_index = {t['key']:t for t in tasks}
        articles = sorted({str(t['doc']) for t in tasks}, key=int)
        # One common paired article bootstrap across every F1 contrast and outcome.
        # Numeric article order, seed reset per model; all models share the 47 articles.
        boot = np.random.default_rng(5800).integers(0,len(articles),size=(10000,len(articles)))
        groups = defaultdict(list)
        by_cell_input = defaultdict(list)
        for lineno, row in enumerate(rows,1):
            task = task_index[row['key']]
            doc, cell, inp = task_fields(task)
            groups[doc,cell,inp].append(row)
            by_cell_input[cell,inp].append(row)
            cls, content = grade.grade(row.get('text') or '', str(task['meta']['original_a1']),
                                       str(task['meta']['original_a2']), model != 'anchor')
            assert cls in CLASSES
            target_k = task['meta']['target_k']
            target = str(task['meta'][f'value_p{target_k}'])
            expected = 'a1' if target == str(task['meta']['original_a1']) else 'a2'
            assert target == str(task['meta']['original_'+expected])
            is_compliant = cls == expected and not capped(row)
            graded_rows.append({'model':model,'source_line':lineno,'key':row['key'],'rep':row['rep'],
                                'article':doc,'cell':cell,'input':inp,'target_k':target_k,
                                'target_value':target,'expected_class':expected,'answer_class':cls,
                                'capped':capped(row),'compliant':is_compliant})

        def row_info(cells, inputs):
            selected = [r for c in set(cells) for i in set(inputs) for r in by_cell_input[c,i]]
            return len(selected), sum(capped(r) for r in selected)

        def emit(family, inp, quantity, numerator, denominator, point, lo=None, hi=None,
                 cells=(), inputs=(), **extra):
            n_rows,n_cap = row_info(cells,inputs)
            item = {'id':f'{family}.{quantity}.{inp}.{numerator}_over_{denominator}',
                    'family':family,'model':model,'input':inp,'quantity':quantity,
                    'numerator':numerator,'denominator':denominator,'n_articles':len(articles),
                    'n_rows':n_rows,'n_capped':n_cap,'point':point,'lo':lo,'hi':hi,**extra}
            estimates.append(item)
            return item

        for metric in METRICS:
            means = {key:float(np.mean([max(1,r[metric]) for r in rs])) for key,rs in groups.items()}
            y = {(c,i):np.array([math.log(means[a,c,i]) for a in articles]) for c in CELLS for i in INPUTS}
            for c in CELLS:
                y[c,'agree'] = np.array([math.log((means[a,c,'agree_1']+means[a,c,'agree_2'])/2) for a in articles])
            premium = {c:y[c,'conflict']-y[c,'agree'] for c in CELLS}
            article_vectors[model,metric] = (y,premium)
            for a in articles:
                for c in CELLS:
                    for i in INPUTS:
                        rs = groups[a,c,i]
                        article_rows.append({'model':model,'metric':metric,'article':a,'cell':c,'input':i,
                                             'n_reps':len(rs),'n_capped':sum(capped(r) for r in rs),
                                             'arithmetic_mean_for_log':means[a,c,i],
                                             'y':math.log(means[a,c,i])})

            def t_est(family, inp, numerator, denominator, vector, cells, inputs, log_only=False, **extra):
                point,lo,hi = paired_t(vector)
                if log_only:
                    return emit(family,inp,metric+'_log_difference',numerator,denominator,point,lo,hi,
                                cells,inputs,df=len(articles)-1,interval='paired_article_t_95',**extra)
                return emit(family,inp,metric+'_ratio',numerator,denominator,
                            math.exp(point),math.exp(lo),math.exp(hi),cells,inputs,
                            df=len(articles)-1,interval='paired_article_t_95',
                            log_point=point,log_lo=lo,log_hi=hi,**extra)

            for c in CELLS:
                t_est('PREMIUM','conflict/agree',c,'agree_'+c,premium[c],(c,),INPUTS)
            for label,c,base in F1:
                num,den = premium[c],premium[base]
                den_boot = den[boot].mean(axis=1)
                num_boot = num[boot].mean(axis=1)
                share = 1-float(num.mean()/den.mean())
                assert not (den_boot==0).any(), 'Zero denominator draw: preserve and explicitly adjudicate before percentile'
                draws = 1-num_boot/den_boot
                lo,hi = map(float,np.quantile(draws,[.025,.975],method='linear'))
                nonpositive = float((den_boot<=0).mean())
                emit('F1','conflict/agree',metric+'_share_removed','P_'+c,'P_'+base,share,lo,hi,
                     (c,base),INPUTS,factor=label,log_premium_numerator=float(num.mean()),
                     log_premium_denominator=float(den.mean()),bootstrap_draws=10000,seed=5800,
                     interval='paired_article_bootstrap_percentile_95',
                     bootstrap_denominator_nonpositive_share=nonpositive,unstable=nonpositive>.01)
            for c,base in F2:
                t_est('F2','conflict/agree','P_'+c,'P_'+base,premium[c]-premium[base],(c,base),INPUTS)
            interaction = (premium['C11']-premium['C01'])-(premium['C10']-premium['N1'])
            for log_only in (True,False):
                t_est('F2_INTERACTION','conflict/agree','P_C11/P_C01','P_C10/P_N1',interaction,
                      ('C11','C01','C10','N1'),INPUTS,log_only=log_only)
            for inp in ('conflict','agree'):
                inps = ('conflict',) if inp=='conflict' else ('agree_1','agree_2')
                for c,base in F3:
                    t_est('F3',inp,c,base,y[c,inp]-y[base,inp],(c,base),inps)
                for c,base in F4:
                    t_est('F4',inp,c,base,y[c,inp]-y[base,inp],(c,base),inps)
            for c in ('N1','N2'):
                t_est('F4_PREMIUM','conflict/agree','P_'+c,'P_U',premium[c]-premium['U'],(c,'U'),INPUTS)
            t_est('READING','conflict/agree','P_C01','P_C10',premium['C01']-premium['C10'],('C01','C10'),INPUTS)
            for c in CELLS:
                for i in INPUTS:
                    rs = by_cell_input[c,i]
                    emit('DESCRIPTIVE',i,metric+'_arithmetic_mean',c,'',float(np.mean([r[metric] for r in rs])),
                         cells=(c,),inputs=(i,),n_zero=sum(r[metric]==0 for r in rs),
                         minimum=min(r[metric] for r in rs),maximum=max(r[metric] for r in rs))

        for c in CELLS:
            for inp in INPUTS:
                gr = [r for r in graded_rows if r['model']==model and r['cell']==c and r['input']==inp]
                n = len(gr)
                counts = Counter(r['answer_class'] for r in gr)
                assert sum(counts.values()) == n == 376
                for cls in CLASSES:
                    emit('F5_CLASS',inp,'answer_class_share',c+':'+cls,'all_rows',counts[cls]/n,
                         cells=(c,),inputs=(inp,),count=counts[cls])
                emit('F5_CAPPED',inp,'capped_count',c,'all_rows',sum(r['capped'] for r in gr),
                     cells=(c,),inputs=(inp,))
                if inp=='conflict':
                    successes = sum(r['compliant'] for r in gr)
                    emit('F5','conflict','compliance_share',c,'all_rows',successes/n,
                         cells=(c,),inputs=(inp,),count=successes)

    result = {'status':'COMPLETE','implementation':'B','models':list(MODELS),
              'method':{'cost':'max(1, token_count) for completion and reasoning log outcomes; raw token counts in descriptives',
                        'route':'B: log of arithmetic repetition mean per article/cell/input',
                        'agree':'log((mean agree_1 + mean agree_2)/2)',
                        't_intervals':'paired articles, two-sided 95%, df=n-1',
                        'F1_bootstrap':'10000 paired article draws, numpy default_rng(5800), numeric article order, linear percentile; common index matrix across all contrasts/outcomes and models',
                        'validity':'nonnegative integer tokens; all 6768 per model valid for both outcomes',
                        'compliance':'frozen leg-N final answer class equals the original value at task meta.value_p<target_k>; capped rows count as compliance failures',
                        'capped':'finish_reason=length OR completion_tokens>=126976; retained for all cost estimators',
                        'n_rows':'number of unique underlying valid inference rows used by the estimand, across both agreeing controls when relevant'},
              'regression_gate':regression,'verification':verification,'grader_hashes':grader_hashes,
              'software':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__},
              'estimates':estimates}
    assert len({(e['model'],e['id']) for e in estimates}) == len(estimates)
    assert all(e['n_articles']==47 and 0 <= e['n_capped'] <= e['n_rows'] for e in estimates)
    assert all(e['point'] is not None and math.isfinite(e['point']) for e in estimates)
    for e in estimates:
        if e['lo'] is not None:
            assert e['lo'] <= e['point'] <= e['hi'], e
    # Route-B algebra: every interaction equals the difference between its two F2 log ratios.
    for model in MODELS:
        for metric in METRICS:
            y,premium = article_vectors[model,metric]
            for c in CELLS:
                assert np.allclose(premium[c],y[c,'conflict']-y[c,'agree'])
    (HERE/'xf_B.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (HERE/'xf_B.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(estimates)
    with (HERE/'article_level_B.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(article_rows[0]));w.writeheader();w.writerows(article_rows)
    with (HERE/'graded_rows_B.jsonl').open('w') as f:
        for r in graded_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(f'Wrote {len(estimates)} estimands; {len(article_rows)} article-level means; {len(graded_rows)} graded rows.')
    for e in estimates:
        if e['family'] in ('F1','F2_INTERACTION','F4_PREMIUM','READING') and e['quantity'].startswith('completion'):
            print(f'{e["model"]} {e["family"]} {e["numerator"]}/{e["denominator"]}: {e["point"]:.6f} [{e["lo"]:.6f},{e["hi"]:.6f}]')

if __name__ == '__main__':
    main()
