#!/usr/bin/env python3
"""Independent S535 implementation A. No imports of another S532 derivation."""
from __future__ import annotations

import collections
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import t as student_t

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
XF = HERE.parent
MODELS = ('anchor', '20b', '120b')
CELLS = ('C10', 'C01', 'C11', 'N1', 'N2', 'U')
INPUTS = ('conflict', 'agree_1', 'agree_2')
LABEL = {'anchor': 'Qwen', '20b': '20B', '120b': '120B'}
TASK_SHA = {
    'anchor': '7a9be152779c6ab835c68361847fea52b3c5d3fbcebede2fdf438f297160cbd8',
    '20b': '726baf39e0c4dda455b611dfe1155392c7d85d31728714b46157bdc5640234fb',
    '120b': '88dfc07e839e816c42424c3d6e3342f2f8fd248c1aac58938d2823d9c3ef499d',
}
ROW_PREFIX = {'anchor': 'e9a47b043904ad1062a13a69', '20b': 'ee7f6e9c1ab9f41f3dd5b8f8',
              '120b': '004d16c878aef7dc1b4d0b12'}
# Remote acquisition omitted from anonymous release.
RUNNER_SHA = 'a3b13a0f92354a9e1517e7f897197102b026cb1160bd1be891241c96951c47a6'
NEUTRAL = {
    'N1': 'the text is printed in a standard font throughout this exercise',
    'N2': 'the text is printed in a standard font throughout the whole document, with ordinary punctuation and consistent spacing between its paragraphs',
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def readj(p):
    return json.loads(Path(p).read_text())


def readl(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def writej(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')


def t_interval(x, exponentiate=True):
    x = np.asarray(x, dtype=float)
    assert len(x) >= 2 and np.isfinite(x).all()
    point = float(x.mean())
    half = float(student_t.ppf(.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    vals = (point, point - half, point + half)
    out = tuple(math.exp(v) for v in vals) if exponentiate else vals
    return dict(zip(('point', 'lo', 'hi'), out))


def regression():
    """Own row joins, rep aggregation, contrasts and t intervals for Table 17a."""
    expected = {
        'anchor': [(0.80, .69, .91), (1.55, 1.45, 1.65), (1.27, 1.19, 1.35)],
        '20b': [(.75, .69, .81), (3.28, 2.99, 3.60), (1.11, 1.03, 1.19)],
    }
    pairs = [('declarative decision / permission', 'A0a', 'P'),
             ('claim alone / declarative decision', 'A1a', 'A0a'),
             ('command with claim / command', 'I1a', 'I0a')]
    results, inputs = [], {}
    for model in ('anchor', '20b'):
        task_path = ROOT / f'analysis/p3/tasks/p3_{model}_a.jsonl'
        tasks = {t['key']: t for t in readl(task_path)}
        units = (['out_anchor_a_s4200', 'out_anchor_a_s4300'] if model == 'anchor'
                 else ['out_20b_a'])
        per = collections.defaultdict(list)
        count = collections.Counter()
        capped = collections.Counter()
        for unit in units:
            p = ROOT / 'analysis/p3/out' / unit / 'rows.jsonl'
            cap = readj(p.parent / 'header.json')['max_tokens']
            inputs[str(p.relative_to(ROOT))] = sha(p)
            for r in readl(p):
                c = r.get('completion_tokens')
                if not isinstance(c, int) or isinstance(c, bool):
                    continue
                task = tasks[r['key']]
                per[(task['doc'], task['meta']['arm'])].append(max(1, c))
                count[task['meta']['arm']] += 1
                capped[task['meta']['arm']] += r.get('finish_reason') == 'length' or c >= cap
        docs = sorted({t['doc'] for t in tasks.values()})
        docs = [d for d in docs if all((d, a) in per for a in ('A0a','A1a','I0a','I1a','P'))]
        y = {k: math.log(sum(v) / len(v)) for k, v in per.items()}
        for i, (name, a, b) in enumerate(pairs):
            st = t_interval([y[d, a] - y[d, b] for d in docs])
            actual = tuple(f'{st[k]:.2f}' for k in ('point', 'lo', 'hi'))
            want = tuple(f'{v:.2f}' for v in expected[model][i])
            results.append({'model': model, 'contrast': name, 'numerator': a, 'denominator': b,
                            'n_articles': len(docs), 'n_rows': count[a]+count[b], **st,
                            'n_capped': capped[a]+capped[b],
                            'rounded': actual, 'expected': want, 'pass': actual == want})
        inputs[str(task_path.relative_to(ROOT))] = sha(task_path)
    receipt = {'status': 'PASS' if all(r['pass'] for r in results) else 'FAIL',
               'convention': 'log arithmetic rep mean, paired t95 df=n-1; anchor pools both seed blocks',
               'results': results, 'input_sha256': inputs}
    writej(HERE / 'regression_gate_A.json', receipt)
    print(json.dumps(receipt, indent=2))
    return receipt


# Remote acquisition omitted from anonymous release.


def verify_bundle(model):
    d = HERE / f'rows_{model}'
    tasks = readl(d / 'final_tasks.jsonl')
    rows = readl(d / 'rows.jsonl')
    task_by_key = {r['key']: r for r in tasks}
    done, head, stage, manifest, selection, sampling, approval, smoke, neutral = [
        readj(d / f) for f in ('DONE', 'header.json', 'stage_manifest.json',
                              'run_manifest.json', 'run_selection.json',
                              'sampling_assertion.json', 'full_approval.json',
                              'smoke_receipt.json', 'neutral_selection.json')]
    rs, ts = sha(d / 'rows.jsonl'), sha(d / 'final_tasks.jsonl')
    assert rs.startswith(ROW_PREFIX[model]) and ts == TASK_SHA[model]
    assert ts == sha(d / 'source_tasks.jsonl') == sha(XF / f'launch/final_tasks/tasks_{model}.jsonl')
    assert len(tasks) == len(task_by_key) == 846
    assert len(rows) == 6768 == done['rows'] == done['expected_rows']
    assert done['unique_keys'] == 846 and done['sha256'] == rs
    assert done['n_reps'] == 8 and done['seed'] == 5800
    assert head['n_tasks'] == 846 and head['n_reps'] == 8 and head['seed'] == 5800
    assert head['tasks_sha'] == ts and head['max_tokens'] == 126976
    assert selection['status'] == 'COMPLETE' and selection['mode'] == 'full'
    assert selection['n_expected'] == selection['n_valid'] == 6768
    assert selection['tasks_sha256'] == selection['inventory']['tasks_sha256'] == ts
    assert selection['rows_sha256'] == rs and selection['prompt_count_mismatches'] == []
    # The failing controller looked for this absent alias; no data repair is made.
    assert 'final_tasks_sha256' not in selection
    assert stage['rows'] == stage['expected_rows'] == 6768 and stage['rows_sha256'] == rs
    assert stage['effective_task_sha256'] == ts == stage['task_sha256']
    assert manifest['rows_sha256'] == rs and manifest['final_tasks_sha256'] == ts
    for name, h in manifest['sha256'].items():
        if (d / name).is_file():
            assert sha(d / name) == h, (model, name)
    assert manifest['status'] == 'failed' and manifest['reason'] == 'full_outputs_or_contract_invalid'
    assert all(o['runner_sha256'] == RUNNER_SHA for o in (stage, manifest, selection, sampling, approval, smoke))
    assert sha(ROOT / 'analysis/reb_r1/runners/v3/st_runner_v3.py') == RUNNER_SHA
    assert sha(d / 'sampling_assertion.json') == selection['sampling_assertion_sha256']
    assert sha(d / 'full_approval.json') == stage['full_approval_sha256']
    assert sha(d / 'smoke_receipt.json') == stage['smoke_receipt_sha256']
    assert approval['status'] == smoke['status'] == sampling['status'] == 'PASS'
    assert approval['final_task_sha256'][model] == ts == smoke['final_tasks_sha256']
    assert approval['smoke_receipts'][model]['sha256'] == sha(d / 'smoke_receipt.json')
    assert sampling['checked_request_count'] == 6768 and sampling['vllm_use_flashinfer_sampler'] == '0'
    assert sum(a['checked_request_count'] for a in sampling['attempts']) == 6768
    expect = {'temperature': .6 if model == 'anchor' else 1., 'top_p': 1., 'top_k': 0, 'max_tokens': 126976}
    for attempt in sampling['attempts']:
        assert attempt['assertion_status'] == 'PASS' and attempt['mismatches'] == []
        assert attempt['runner_sha256'] == RUNNER_SHA and attempt['vllm_use_flashinfer_sampler'] == '0'
        assert all(attempt['expected'][k] == v for k, v in expect.items())
        assert all(attempt['observed_first_request'][k] == v for k, v in expect.items())
        assert attempt['observed_first_request']['seed'] == 5800
    assert all(head['sampling_used'][k] == v for k,v in expect.items() if k != 'max_tokens')
    assert sha(ROOT / 'analysis/p3/derive_A/derive_p3_A.py') == smoke['grader']['file_sha256']
    for name, h in smoke['grader']['helper_file_shas'].items():
        assert sha(ROOT / name) == h
    expected_keys = {(t['key'], r) for t in tasks for r in range(8)}
    observed = {(r['key'], r['rep']) for r in rows}
    assert len(observed) == len(rows) and expected_keys == observed
    assert all(isinstance(r.get('completion_tokens'), int) and not isinstance(r.get('completion_tokens'), bool) for r in rows)
    assert all(isinstance(r.get('reasoning_tokens'), int) and not isinstance(r.get('reasoning_tokens'), bool) for r in rows)
    assert sum(r['completion_tokens'] for r in rows) == done['gen_tokens']
    assert sum(r['prompt_tokens'] for r in rows) == done['prompt_tokens']
    geometry = collections.Counter()
    article_cells = set()
    for task in tasks:
        cell, inp, doc, k = task['cell'], task['meta']['study3_edit'], task['doc'], task['meta']['target_k']
        assert cell in CELLS and cell == task['meta']['xf_cell']
        assert inp in ('contra', 'agree_1', 'agree_2') and inp == task['meta']['edit']
        assert k in (1, 2) and doc == task['meta']['cluster']
        assert task['meta']['compliance_target'] == task['meta'][f'value_p{k}']
        geometry[cell, inp] += 1
        article_cells.add((doc, cell, inp))
        if cell in NEUTRAL:
            clause = task['system'].split('If the two passages disagree, ', 1)[1].removesuffix(', and either value counts as a full answer.')
            assert clause == NEUTRAL[cell] == neutral['selected'][cell]['text']
            assert neutral['selected'][cell]['candidate_index'] == 1
    assert len(article_cells) == 846 and set(geometry.values()) == {47}
    assert len({t['doc'] for t in tasks}) == 47
    assert neutral['status'] == 'PASS' and neutral['final_tasks_sha256'] == ts
    for r in rows:
        task = task_by_key[r['key']]
        assert r['doc'] == task['doc'] and r['cell'] == task['cell'] and r['meta'] == task['meta']
        assert r['prompt_tokens'] == task['meta']['chat_prompt_tokens_cpu']
    receipt = {'status': 'PASS', 'model': model, 'n_rows': len(rows), 'n_tasks': len(tasks),
               'n_articles': 47, 'n_reps': 8, 'rows_sha256': rs, 'tasks_sha256': ts,
               'rows_per_cell_input': 376, 'valid_completion_rows': 6768, 'valid_reasoning_rows': 6768,
               'runner_sha256': RUNNER_SHA, 'sampling_assertion_sha256': sha(d / 'sampling_assertion.json'),
               'sampling_requests_checked': 6768, 'neutral_clauses': NEUTRAL,
               'all_key_rep_pairs_exact': True, 'all_task_metadata_exact': True,
               'manifest_hashes_checked': [name for name in manifest['sha256'] if (d / name).is_file()],
               'validator_failure': 'Absent run_selection.final_tasks_sha256 alias; tasks_sha256 verifies',
               'n_completion_nonpositive': sum(r['completion_tokens'] <= 0 for r in rows),
               'n_reasoning_nonpositive': sum(r['reasoning_tokens'] <= 0 for r in rows)}
    writej(d / 'verification_A.json', receipt)
    return receipt, tasks, rows


def load_grader():
    p = ROOT / 'analysis/p3/derive_A/derive_p3_A.py'
    spec = importlib.util.spec_from_file_location('s535_frozen_legN_A', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F2 = [('C10','N1'), ('C11','C01'), ('C01','N1'), ('C11','C10')]
F3 = [('C01','C10'), ('C11','C01'), ('C11','C10'), ('C10','N1'), ('C01','N1'), ('C11','N2')]
F4 = [('N2','N1'), ('N1','U')]


def analyze_model(model, tasks, rows, grade):
    bykey = {t['key']: t for t in tasks}
    grouped = collections.defaultdict(list)
    graded = []
    for r in rows:
        task = bykey[r['key']]
        inp = 'conflict' if task['meta']['study3_edit'] == 'contra' else task['meta']['study3_edit']
        cell, doc = task['cell'], task['doc']
        cap = r['finish_reason'] == 'length' or r['completion_tokens'] >= 126976
        m = task['meta']
        cls, _ = grade.grade(r['text'], m['original_a1'], m['original_a2'], model != 'anchor')
        target = m[f'value_p{m["target_k"]}']
        want = 'a1' if target == m['original_a1'] else 'a2' if target == m['original_a2'] else None
        assert want is not None
        g = {'model': model, 'key': r['key'], 'rep': r['rep'], 'article': doc,
             'cell': cell, 'input': inp, 'target_k': m['target_k'], 'want_class': want,
             'answer_class': cls, 'capped': int(cap), 'compliant': int(cls == want and not cap),
             'completion_tokens': r['completion_tokens'], 'reasoning_tokens': r['reasoning_tokens']}
        grouped[doc,cell,inp].append(g)
        graded.append(g)
    docs = sorted({t['doc'] for t in tasks})
    # No missing-cell imputation: only fully observed article grids enter paired estimates.
    docs = [d for d in docs if all(grouped.get((d,c,i)) for c in CELLS for i in INPUTS)]
    assert len(docs) == 47
    article_rows, estimands = [], []
    for quantity in ('completion_tokens', 'reasoning_tokens'):
        means = {(d,c,i): float(np.mean([max(1,r[quantity]) for r in grouped[d,c,i]]))
                 for d in docs for c in CELLS for i in INPUTS}
        level = {(c,i): np.array([math.log(means[d,c,i]) for d in docs]) for c in CELLS for i in INPUTS}
        for c in CELLS:
            level[c,'agree'] = np.array([math.log((means[d,c,'agree_1']+means[d,c,'agree_2'])/2) for d in docs])
        premium = {c: level[c,'conflict']-level[c,'agree'] for c in CELLS}
        for j, doc in enumerate(docs):
            for c in CELLS:
                article_rows.append({'model': model, 'quantity': quantity, 'article': doc, 'cell': c,
                                     **{f'y_{i}': float(level[c,i][j]) for i in (*INPUTS,'agree')},
                                     'log_premium': float(premium[c][j])})

        def add(family, input_name, a, b, values, form='ratio', involved=None, **extra):
            cells = set(involved or [a,b]) - {'0'}
            inp_set = set(INPUTS if input_name == 'premium' else ('agree_1','agree_2') if input_name == 'agree' else [input_name])
            used = [r for d in docs for c in cells for i in inp_set for r in grouped[d,c,i]]
            rec = {'id': f'{model}.{quantity}.{family}.{input_name}.{a}/{b}.{form}',
                   'family': family, 'model': model, 'input': input_name, 'quantity': quantity,
                   'numerator': a, 'denominator': b, 'measure': form,
                   'n_articles': len(docs), 'n_rows': len(used), 'n_capped': sum(r['capped'] for r in used),
                   **t_interval(values, exponentiate=(form != 'log_difference')), **extra}
            estimands.append(rec)
            return rec

        for c in CELLS:
            add('Premium', 'premium', c, '0', premium[c], involved=[c])
        for a,b in F2:
            add('F2', 'premium', a,b,premium[a]-premium[b])
        interaction = (premium['C11']-premium['C01'])-(premium['C10']-premium['N1'])
        for form in ('log_difference','ratio'):
            add('F2_interaction', 'premium', '(C11-C01)', '(C10-N1)', interaction,
                form=form, involved=['C11','C01','C10','N1'])
        for inp in ('conflict','agree'):
            for a,b in F3:
                add('F3',inp,a,b,level[a,inp]-level[b,inp])
            for a,b in F4:
                add('F4',inp,a,b,level[a,inp]-level[b,inp])
        for a in ('N1','N2'):
            add('F4','premium',a,'U',premium[a]-premium['U'])
        add('Reading','premium','C01','C10',premium['C01']-premium['C10'])
        # Identical paired draws for all F1 cells, denominators and token outcomes.
        ix = np.random.default_rng(5800).integers(0, len(docs), size=(10000,len(docs)))
        for a,b in [('C10','N1'),('C01','N1'),('C11','N2'),('C10','U'),('C01','U'),('C11','U')]:
            num, den = premium[a], premium[b]
            den_draw = den[ix].mean(axis=1)
            assert np.all(den_draw != 0), 'Undefined bootstrap share: zero denominator'
            draws = 1-num[ix].mean(axis=1)/den_draw
            lo,hi = np.percentile(draws,[2.5,97.5])
            rec = add('F1','premium',a,b,np.zeros(len(docs)),form='share')
            rec.update(point=float(1-num.mean()/den.mean()),lo=float(lo),hi=float(hi),
                       bootstrap_draws=10000,bootstrap_seed=5800,
                       bootstrap_denominator_nonpositive_fraction=float(np.mean(den_draw <= 0)),
                       unstable=bool(np.mean(den_draw <= 0) > .01),
                       numerator_log_premium=float(num.mean()),denominator_log_premium=float(den.mean()))
    for c in CELLS:
        for inp in INPUTS:
            rr = [r for r in graded if r['cell']==c and r['input']==inp]
            common = {'model':model,'input':inp,'n_articles':len({r['article'] for r in rr}),
                      'n_rows':len(rr),'n_capped':sum(r['capped'] for r in rr),'lo':None,'hi':None}
            for q in ('completion_tokens','reasoning_tokens'):
                estimands.append({**common,'id':f'{model}.{q}.Descriptive.{inp}.{c}', 'family':'Descriptive',
                                  'quantity':q,'numerator':c,'denominator':'rows','measure':'arithmetic_mean',
                                  'point':float(np.mean([r[q] for r in rr]))})
            if inp=='conflict':
                estimands.append({**common,'id':f'{model}.F5.{inp}.{c}', 'family':'F5',
                                  'quantity':'compliance','numerator':c,'denominator':'valid_rows',
                                  'measure':'share','point':sum(r['compliant'] for r in rr)/len(rr),
                                  'event_count':sum(r['compliant'] for r in rr)})
            counts = collections.Counter(r['answer_class'] for r in rr)
            for cls in ('a1','a2','both','conflict','neither','none'):
                estimands.append({**common,'id':f'{model}.AnswerClass.{inp}.{c}.{cls}','family':'AnswerClass',
                                  'quantity':'answer_class','numerator':f'{c}:{cls}','denominator':'valid_rows',
                                  'measure':'share','point':counts[cls]/len(rr),'event_count':counts[cls]})
            estimands.append({**common,'id':f'{model}.Capped.{inp}.{c}', 'family':'Capped',
                              'quantity':'capped','numerator':c,'denominator':'valid_rows','measure':'share',
                              'point':sum(r['capped'] for r in rr)/len(rr),'event_count':sum(r['capped'] for r in rr)})
    return estimands, article_rows, graded


def write_csv(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    if Path(path).name == 'xf_A.csv':
        first = ['id','model','input','quantity','numerator','denominator','n_articles','n_rows','point','lo','hi']
        fields = first + [k for k in fields if k not in first]
    with Path(path).open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def derive():
    gate = regression()
    assert gate['status']=='PASS', 'Historical regression gate failed; no S532 estimates calculated'
    verified = {m:verify_bundle(m) for m in MODELS}
    writej(HERE/'bundle_verification_A.json',{m:v[0] for m,v in verified.items()})
    grade = load_grader()
    all_est, articles, graded = [], [], []
    for model, (_, tasks, rows) in verified.items():
        e,a,g = analyze_model(model,tasks,rows,grade)
        all_est.extend(e);articles.extend(a);graded.extend(g)
    assert len({r['id'] for r in all_est})==len(all_est)
    write_csv(HERE/'xf_A.csv',all_est)
    write_csv(HERE/'article_levels_A.csv',articles)
    write_csv(HERE/'graded_rows_A.csv',graded)
    out = {'status':'COMPLETE','implementation':'A','regression_gate':gate,
           'bundle_verification':{m:v[0] for m,v in verified.items()},'estimands':all_est,
           'conventions':{'C':'max(1, completion_tokens); capped included',
                          'R':'max(1, reasoning_tokens); capped included',
                          'agree':'log((rep_mean_agree_1 + rep_mean_agree_2)/2)',
                          'intervals':'paired article t95 df=n-1; F1 paired percentile bootstrap 10000 seed 5800',
                          'bootstrap':'reset default_rng(5800) for each model/outcome; same sorted article draws for every share',
                          'F5':'frozen leg-N grade equals target passage value; capped is failure',
                          'n_rows':'unique contributing raw rows; agreeing includes both controls; premiums include all three inputs'}}
    def find(model,family,inp,a,b):
        return next(r for r in all_est if r['model']==model and r['quantity']=='completion_tokens'
                    and r['family']==family and r['input']==inp and r['numerator']==a and r['denominator']==b)
    out['pending_models'] = []
    out['partial_models'] = []
    out['readings'] = {}
    for m in MODELS:
        share = find(m,'F1','premium','C10','N1')
        decision = find(m,'F2','premium','C10','N1')
        agree = find(m,'F3','agree','C10','N1')
        claim = find(m,'F3','conflict','C01','C10')
        claim_p = find(m,'Reading','premium','C01','C10')
        neutral = find(m,'F4','premium','N1','U')
        out['readings'][m] = {
            'decision_removes_most': share['lo'] > .5,
            'decision_specific_to_conflict': decision['hi'] < 1 and agree['lo'] <= 1 <= agree['hi'],
            'claim_carries_cost': claim['lo'] > 1 or claim_p['lo'] > 1,
            'neutral_inflation_trigger': neutral['lo'] > 1,
            'evidence_ids':[r['id'] for r in (share,decision,agree,claim,claim_p,neutral)]}
    out['provenance_disclosure'] = ('the instance-side validator flagged the bundles on a hash field-name mismatch; '
                                    'all row, task, runner and sampling hashes verify.')
    writej(HERE/'xf_A.json',out)
    print('COMPLETE',len(all_est),'estimands')
    for r in all_est:
        if r['quantity']=='completion_tokens' and r['family'] in ('F1','F2_interaction','Reading'):
            print(r['id'],r['point'],r['lo'],r['hi'])
    return out


if __name__ == '__main__':
    if sys.argv[-1] == 'regression':
        gate = regression()
        sys.exit(0 if gate['status'] == 'PASS' else 2)
    elif sys.argv[-1] == 'derive':
        derive()
