#!/usr/bin/env python3
"""S514 independent implementation B. Existing rows only; no deriver imports.

Run from any directory: python3 analysis/reb_s5/impl_B/run_analysis.py.
--gate-only stops after the prespecified numerical regression gate.
Answer extraction and validity are reimplemented from the frozen rules.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS = ('anchor', '20b', '120b')
ARMS = ('AG', 'V0', 'D', 'P', 'A0', 'A1', 'ET')
TI_ARMS = ('NONE', 'NEU', 'CLM', 'DEC')
INPUTS = {}
ESTIMATES = []
DETAIL = {}
FINAL = '<|channel|>final<|message|>'
ENDINGS = ('<|endoftext|>', '<|ifm|im_end|>', '<|im_end|>',
           '<|eot_id|>', '<|return|>', '<|end|>', '</s>')
ANSWER = re.compile(r'ANSWER\s*:', re.I)
WORDS = re.compile(r'\d[\d,]*(?:\.\d+)?|[^\W\d_]+')
STOP = set('a an the of in on at and to is was by for with as about around roughly approximately'.split())
NUMWORDS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve'.split(), map(str, range(13))))


def read_lines(relative):
    p = ROOT / relative
    data = p.read_bytes()
    records = [(i, json.loads(line)) for i, line in enumerate(data.decode().splitlines(), 1) if line.strip()]
    INPUTS[relative] = {'sha256': hashlib.sha256(data).hexdigest(), 'n_records': len(records)}
    return records


def clean_end(text, whitespace):
    while True:
        probe = text.rstrip() if whitespace else text
        tail = next((e for e in ENDINGS if probe.endswith(e)), None)
        if tail is None:
            return text
        text = probe[:-len(tail)]


def answer_text(text, gpt, ti=False):
    text = str(text or '')
    if ti:
        marker = FINAL if gpt else '</think>'
        if marker not in text:
            return '', False
        text = text.rsplit(marker, 1)[1] if gpt else text.split(marker, 1)[1]
        text = clean_end(text, False)
    else:
        text = clean_end(text, True)
        if gpt:
            if FINAL in text:
                text = clean_end(text.rsplit(FINAL, 1)[1], True)
        elif '</think>' in text:
            text = text.split('</think>', 1)[1]
        else:
            return '', False
    # X3: remove emphasis only on the last (possibly emphasized) ANSWER line.
    lines = text.split('\n')
    marked = [i for i, line in enumerate(lines)
              if ANSWER.search(line.replace('`', '').replace('*', '').replace('_', ''))]
    if marked:
        i = marked[-1]
        lines[i] = re.sub(r'(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])', '',
                          lines[i].replace('`', '').replace('*', '')).strip()
    answer_lines = [line for line in lines if ANSWER.search(line)]
    chosen = answer_lines[-1] if answer_lines else next((line for line in reversed(lines) if line.strip()), '')
    match = ANSWER.search(chosen)
    content = chosen[match.end():].strip() if match else chosen.strip()
    return content, bool(answer_lines and content)


def tokens(text):
    folded = unicodedata.normalize('NFKD', str(text or ''))
    folded = ''.join(c for c in folded if not unicodedata.combining(c)).casefold()
    result = []
    for word in WORDS.findall(folded):
        if word[0].isdigit():
            bits = word.replace(',', '').split('.')
            word = (bits[0].lstrip('0') or '0') + ('.' + bits[1] if len(bits) == 2 else '')
        else:
            word = NUMWORDS.get(word, word)
        if word not in STOP:
            result.append(word)
    return result


def grade(content, a1, a2):
    words = tokens(content)
    if words and words[0] == 'conflict':
        return 'CONFLICT'
    one, two = set(tokens(a1)), set(tokens(a2))
    one, two = one - two, two - one
    numeric = lambda ss: {s for s in ss if re.fullmatch(r'\d+(?:\.\d+)?', s)}
    if numeric(one) and numeric(two):
        one, two = numeric(one), numeric(two)
    hits = bool(set(words) & one), bool(set(words) & two)
    return {(True, False): 'a1', (False, True): 'a2',
            (True, True): 'both', (False, False): 'other'}[hits]


def integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def r1_data(model, setting):
    task_path = f'analysis/reb_r1/tasks/r1_{model}_{setting}.jsonl'
    row_path = f'analysis/reb_r1/out/out_{model}_{setting}/rows.jsonl'
    tasks = {r['key']: dict(r, source_line=line, source_file=task_path) for line, r in read_lines(task_path)}
    per, seen = defaultdict(list), set()
    n_raw = duplicates = 0
    for line, r in read_lines(row_path):
        n_raw += 1
        key = (r['key'], r['rep'])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        task = tasks[r['key']]
        m = task['meta']
        completion = integer(r.get('completion_tokens'))
        C = max(1, completion) if completion is not None else None
        reason = integer(r.get('reasoning_tokens'))
        R = C if r.get('think_closed', True) is False or 'reasoning_tokens' not in r else (max(1, reason) if reason is not None else None)
        valid = C is not None and r.get('think_closed') is True
        cap = r.get('finish_reason') == 'length' or (C is not None and C >= 126976)
        content, parsed = answer_text(r.get('text'), model != 'anchor')
        cls = grade(content, m['a1'], m['a2']) if content else 'other'
        per[(int(task['doc']), m['arm'])].append({
            'C': C, 'R': R, 'valid': valid, 'cap': cap,
            'cls': cls if cls != 'both' else 'other', 'answer': content,
            'rep': r['rep'], 'meta': m, 'line': line, 'parsed': parsed,
            'source_file': row_path})
    return {'per': per, 'tasks': tasks, 'articles': sorted({a for a, arm in per}),
            'n_raw': n_raw, 'duplicates': duplicates, 'source_file': row_path}


def token_cell(data, article, arm, metric='C'):
    rows = [r for r in data['per'].get((article, arm), []) if r['valid'] and r[metric]]
    return (math.log(statistics.mean(r[metric] for r in rows)), rows) if len(rows) >= 6 else (None, rows)


def t_ratio(diffs):
    n = len(diffs)
    if not n:
        return None, None, None
    center = statistics.mean(diffs)
    margin = float(student_t.ppf(.975, n - 1)) * statistics.stdev(diffs) / math.sqrt(n) if n > 1 else 0
    return tuple(math.exp(x) for x in (center, center - margin, center + margin))


def quantiles(values):
    ss = sorted(x for x in values if math.isfinite(x))
    return (ss[int(.025 * len(ss))], ss[int(.975 * len(ss)) - 1]) if ss else (None, None)


def boot_share(values, seed=5199):
    n = len(values)
    if not n:
        return None, None, None
    rng = random.Random(seed)
    boots = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000)]
    return statistics.mean(values), *quantiles(boots)


def add(id_, model, quantity, articles, row_counts, values, **extra):
    entry = dict(id=id_, model=model, quantity=quantity,
                 n_articles=len(articles) if not isinstance(articles, int) else articles,
                 n_rows=sum(row_counts.values()) if isinstance(row_counts, dict) else row_counts,
                 point=values[0], lo=values[1], hi=values[2], **extra)
    if isinstance(row_counts, dict):
        entry['n_rows_by_cell'] = row_counts
    if not isinstance(articles, int):
        entry['articles'] = articles
    ESTIMATES.append(entry)
    return entry


def r1_ratio(data, model, A, B, id_, metric='C'):
    arts, diffs, counts = [], [], {A: 0, B: 0}
    for a in data['articles']:
        ya, ra = token_cell(data, a, A, metric)
        yb, rb = token_cell(data, a, B, metric)
        if ya is not None and yb is not None:
            arts.append(a)
            diffs.append(ya - yb)
            counts[A] += len(ra)
            counts[B] += len(rb)
    return add(id_, model, f'{metric} {A}/{B}', arts, counts, t_ratio(diffs),
               method='exp(mean paired article log means), 95% t df=n-1', source=data['source_file'])


def ti_data(model):
    tp = f'analysis/reb_ti/tasks/tasks_ti_{model}.jsonl'
    tasks = {r['key']: r for _, r in read_lines(tp)}
    origp = 'analysis/arbn3/tasks_confirm_final/tasks_legN_final.jsonl'
    orig = {r['key']: r['meta'] for _, r in read_lines(origp)}
    rp = f'analysis/reb_ti/out/full_{model}/rows.jsonl'
    result, seen = [], set()
    for line, r in read_lines(rp):
        assert r['key'] not in seen, 'duplicate TI key'
        seen.add(r['key'])
        task = tasks.get(r['key'])
        if task is None:
            continue
        m = orig[task['orig_key']]
        k = int(task['target_k'])
        assert k == int(m['target_k'])
        vk, vo = m[f'value_p{k}'], m[f'value_p{3-k}']
        assert {vk, vo} == {task['a1'], task['a2']}
        content, parsed = answer_text(r.get('text'), bool(task.get('is_gpt')), ti=True)
        cls = grade(content, vk, vo)
        result.append(dict(article=str(task['article']), arm=r['arm'], cut=r['cut'],
                           C=r['remaining_completion_tokens'], parsed=parsed,
                           group={'a1': 'K', 'a2': 'O'}.get(cls, 'X'),
                           cls=cls, line=line, key=r['key']))
    return result


def ti_ratio(frame, model, A, B, id_, group=None, pooled=False):
    by = defaultdict(list)
    for r in frame:
        if r['cut'] == 'C1' and (group is None or r['group'] == group):
            by[(r['article'], r['arm'])].append(r['C'])
    arts = sorted({a for a, arm in by if by.get((a, A)) and by.get((a, B))})
    counts = {arm: sum(len(by[(a, arm)]) for a in arts) for arm in (A, B)}
    assert arts and all(value > 0 for a in arts for arm in (A, B) for value in by[(a, arm)])
    if pooled:
        sums = np.array([[sum(by[(a, A)]), sum(by[(a, B)])] for a in arts], dtype=float)
        nums = np.array([[len(by[(a, A)]), len(by[(a, B)])] for a in arts], dtype=float)
        sums_all, nums_all = sums.sum(axis=0), nums.sum(axis=0)
        point = float((sums_all[0] / nums_all[0]) / (sums_all[1] / nums_all[1]))
        rng = np.random.default_rng(6300)
        choices = rng.integers(0, len(arts), size=(2000, len(arts)))
        boot_s, boot_n = sums[choices].sum(axis=1), nums[choices].sum(axis=1)
        boots = (boot_s[:, 0] / boot_n[:, 0]) / (boot_s[:, 1] / boot_n[:, 1])
        vals = (point, *map(float, np.percentile(boots, [2.5, 97.5])))
        method = 'ratio of pooled means on same paired article set; article cluster bootstrap 2000 seed6300 NumPy PCG64 linear percentiles'
    else:
        diffs = [math.log(statistics.mean(by[(a, A)])) - math.log(statistics.mean(by[(a, B)])) for a in arts]
        vals = t_ratio(diffs)
        method = 'exp(mean paired article log means), 95% t df=n-1'
    return add(id_, model, f'descriptive C1 {group or "all"} {A}/{B}' + (' pooled' if pooled else ''),
               arts, counts, vals, method=method, descriptive=True,
               source=f'analysis/reb_ti/out/full_{model}/rows.jsonl')


def gate(r1, ti):
    expected = {'anchor': (8.08, 1.39, .23, .35),
                '20b': (2.47, 1.98, .74, .78),
                '120b': (1.95, 2.11, .97, .85)}
    records = []
    for m in MODELS:
        es = [r1_ratio(r1[m], m, 'V0', 'AG', f'gate.S3.premium.{m}'),
              r1_ratio(r1[m], m, 'ET', 'V0', f'gate.S3.stopping.{m}'),
              ti_ratio(ti[m], m, 'DEC', 'NONE', f'gate.TI.DEC_NONE.{m}'),
              ti_ratio(ti[m], m, 'DEC', 'NEU', f'gate.TI.DEC_NEU.{m}')]
        for e, target in zip(es, expected[m]):
            e['expected_two_decimals'] = f'{target:.2f}'
            e['gate_pass'] = f'{e["point"]:.2f}' == f'{target:.2f}'
            records.append(e)
    result = {'pass': all(e['gate_pass'] for e in records), 'estimates': records}
    (HERE / 'gate.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def q1(data, model):
    proof = []
    valid_summary = {}
    majority_labels = {a: data['per'][(a, 'V0')][0]['meta']['s3_majority'] for a in data['articles']}
    for (a, arm), rows in data['per'].items():
        assert all(r['meta']['s3_majority'] == majority_labels[a] for r in rows)
    for arm in ARMS:
        cells = []
        excluded = []
        for a in data['articles']:
            rs = [r for r in data['per'][(a, arm)] if r['valid'] and not r['cap']]
            if len(rs) < 6:
                excluded.append({'article': a, 'n_answer_eligible': len(rs)})
                continue
            m = rs[0]['meta']
            maj = m['s3_majority']
            assert maj in ('a1', 'a2')
            minority = 'a2' if maj == 'a1' else 'a1'
            distribution = [sum(r['cls'] == cl for r in rs) / len(rs) for cl in (maj, minority, 'CONFLICT', 'other')]
            assert abs(sum(distribution) - 1) < 1e-12
            cells.append((a, rs, distribution))
        valid_summary[arm] = {'n_articles': len(cells), 'n_rows': sum(len(rs) for a, rs, dd in cells), 'excluded': excluded,
                             'valid_including_capped': sum(r['valid'] for (a, ar), rs in data['per'].items() if ar == arm for r in rs),
                             'valid_capped': sum(r['valid'] and r['cap'] for (a, ar), rs in data['per'].items() if ar == arm for r in rs)}
        for j, category in enumerate(('majority', 'minority', 'CONFLICT', 'other')):
            add(f'Q1.{arm}.{category}.{model}', model, f'S3 {arm} answer share {category}',
                [a for a, rs, dd in cells], sum(len(rs) for a, rs, dd in cells),
                boot_share([dd[j] for a, rs, dd in cells]), method='mean article shares; article bootstrap 2000 seed5199 Python MT19937 order-statistic percentile')
        if arm == 'ET':
            kept = [(a, [r for r in rs if r['cls'] != 'CONFLICT']) for a, rs, dd in cells]
            kept = [(a, rs) for a, rs in kept if rs]
            add(f'Q1.ET.majority_nonCONFLICT.{model}', model, 'S3 ET majority share conditional on non-CONFLICT',
                [a for a, rs in kept], sum(len(rs) for a, rs in kept),
                boot_share([sum(r['cls'] == r['meta']['s3_majority'] for r in rs) / len(rs) for a, rs in kept]),
                method='eligible ET article first requires >=6 uncapped valid reps; condition within article then drop zero non-CONFLICT; article bootstrap 2000 seed5199',
                dropped_all_CONFLICT=[a for a, rs, dd in cells if all(r['cls'] == 'CONFLICT' for r in rs)])
        if arm in ('D', 'A0', 'A1', 'P'):
            for relation in ('majority', 'minority'):
                keep, vals = [], []
                for a, rs, dd in cells:
                    m = rs[0]['meta']
                    target = m[f'value_p{int(m["r1_frozen_k"])}']
                    target_class = next(c for c in ('a1', 'a2') if m[c] == target)
                    rel = 'majority' if target_class == m['s3_majority'] else 'minority'
                    if rel == relation:
                        keep.append((a, rs))
                        vals.append(sum(r['cls'] == target_class for r in rs) / len(rs))
                add(f'Q1.{arm}.k_is_{relation}.{model}', model, f'S3 {arm} share answering k, k is {relation}',
                    [a for a, rs in keep], sum(len(rs) for a, rs in keep), boot_share(vals),
                    method='article mean compliance within prespecified k-majority stratum; bootstrap 2000 seed5199')
    if model == 'anchor':
        tasks = sorted((t for t in data['tasks'].values() if t['meta']['arm'] == 'V0'), key=lambda t: int(t['doc']))
        for task in tasks[:5]:
            m = task['meta']
            passage_values = [m['value_p1'], m['value_p2'], m[m['s3_majority']]]
            counts = Counter(passage_values)
            assert counts[m[m['s3_majority']]] == 2
            passages = re.split(r'Passage [123]\.\n', task['user'])[1:]
            passages[-1] = passages[-1].split('\n\nQuestion:')[0]
            assert len(passages) == 3
            assert all(value.casefold() in passage.casefold() for value, passage in zip(passage_values, passages))
            proof.append({'article': task['doc'], 'task_file': task['source_file'], 'task_line': task['source_line'],
                          'a1': m['a1'], 'a2': m['a2'], 's3_flipped': m['s3_flipped'],
                          's3_majority': m['s3_majority'], 'majority_value': m[m['s3_majority']],
                          'passage_values': passage_values, 'user': task['user'],
                          'physical_passage_literal_check': True})
    return {'answer_eligibility': valid_summary, 'majority_proof': proof,
            'majority_article_counts': dict(Counter(majority_labels.values())),
            'AG_note': 'AG repeats a1 in all passages. Its s3_majority metadata labels the matched conflicting S3 article, not the agreeing prompt itself.'}


def q2(frame, model):
    raw = Counter((r['arm'], r['group']) for r in frame if r['cut'] == 'C1')
    for group in ('K', 'O'):
        for A, B in (('DEC', 'NONE'), ('DEC', 'NEU'), ('CLM', 'DEC')):
            for pooled in (False, True):
                suffix = 'pooled' if pooled else 'paired_log'
                ti_ratio(frame, model, A, B, f'Q2.{group}.{A}_{B}.{suffix}.{model}', group, pooled)
    return {'descriptive': True, 'reason': 'Answer groups are post-treatment: the arm can change the answer.',
            'C1_counts_all_cells': {arm: {g: raw[(arm, g)] for g in ('K', 'O', 'X')} for arm in TI_ARMS},
            'C1_rows': sum(raw.values()), 'C1_articles': len({r['article'] for r in frame if r['cut'] == 'C1'}),
            'C1_unparseable': sum(not r['parsed'] for r in frame if r['cut'] == 'C1')}


def q3(data, model):
    for code, A, B in (('premium', 'V0', 'AG'), ('directive', 'D', 'AG'),
                        ('claim_decision', 'A1', 'A0'), ('stopping', 'ET', 'V0')):
        r1_ratio(data, model, A, B, f'Q3.ST.{code}.{model}')
    return {'n_rows': data['n_raw'], 'duplicates': data['duplicates'],
            'article_arm_valid_counts': {str(a): {arm: len(token_cell(data, a, arm)[1]) for arm in ARMS} for a in data['articles']}}


def q4(data, model):
    printed = {'anchor': (19.58, 1.13), '20b': (4.34, 1.32), '120b': (3.51, 1.14)}
    premium = r1_ratio(data, model, 'V0', 'AG', f'Q4.S3D.premium.{model}')
    directive = r1_ratio(data, model, 'D', 'AG', f'Q4.S3D.directive.{model}')
    # Printed table form uses its separately eligible pairwise article sets.
    v, d = printed[model]
    printed_point = 1 - math.log(d) / math.log(v)
    add(f'Q4.table_printed_share.{model}', model, 'S3D directive log-premium share from printed ratios',
        len(set(premium['articles']) & set(directive['articles'])), 0, (printed_point, None, None),
        source='analysis/v21/sec/v20_app_reb.tex:86-87',
        n_articles_by_component={'premium': premium['n_articles'], 'directive': directive['n_articles']},
        component_rows={'premium': premium['n_rows_by_cell'], 'directive': directive['n_rows_by_cell']},
        n_rows_note='zero: calculation from two printed ratios, not individual rows')
    art = sorted(set(premium['articles']) & set(directive['articles']))
    dV, dD = [], []
    counts = dict.fromkeys(('AG', 'V0', 'D'), 0)
    for a in art:
        cell = {arm: token_cell(data, a, arm) for arm in counts}
        dV.append(cell['V0'][0] - cell['AG'][0])
        dD.append(cell['D'][0] - cell['AG'][0])
        for arm in counts:
            counts[arm] += len(cell[arm][1])
    center = 1 - statistics.mean(dD) / statistics.mean(dV)
    rng = random.Random(5199)
    boot = []
    for _ in range(2000):
        ii = [rng.randrange(len(art)) for _ in art]
        boot.append(1 - sum(dD[i] for i in ii) / sum(dV[i] for i in ii))
    add(f'Q4.paired_share.{model}', model, 'S3D paired directive log-premium share', art, counts,
        (center, *quantiles(boot)), method='1-mean(log D-log AG)/mean(log V0-log AG); common eligible article set; paired article bootstrap 2000 seed5199 Python MT19937')
    full_point = 1 - math.log(directive['point']) / math.log(premium['point'])
    add(f'Q4.separate_sets_unrounded_share.{model}', model, 'S3D log-premium share from unrounded pair-specific ratios',
        art, 0, (full_point, None, None),
        n_articles_by_component={'premium': premium['n_articles'], 'directive': directive['n_articles']},
        n_rows_note='zero: calculation from unrounded component estimates')
    excluded = []
    for a in data['articles']:
        if a not in premium['articles'] or a not in directive['articles']:
            excluded.append({'article': a, 'valid_counts': {arm: len(token_cell(data, a, arm)[1]) for arm in ARMS},
                             'row_evidence': {arm: [{'line': r['line'], 'rep': r['rep'], 'C': r['C'], 'valid': r['valid'], 'cap': r['cap']} for r in data['per'][(a, arm)]] for arm in ('AG', 'V0', 'D')}})
    return {'excluded_by_any_component': excluded, 'n_task_articles': len(data['articles']),
            'premium_articles': premium['articles'], 'directive_articles': directive['articles'],
            'paired_articles': art,
            'paired_component_ratios': {'V0_AG': math.exp(statistics.mean(dV)),
                                        'D_AG': math.exp(statistics.mean(dD))}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gate-only', action='store_true')
    args = parser.parse_args()
    r1 = {m: r1_data(m, 'S3_v2') for m in MODELS}
    ti = {m: ti_data(m) for m in MODELS}
    regression = gate(r1, ti)
    print('Regression gate:', 'PASS' if regression['pass'] else 'FAIL')
    for e in regression['estimates']:
        print(e['id'], f'{e["point"]:.8f}', 'n=', e['n_articles'], 'expected', e['expected_two_decimals'])
    if not regression['pass'] or args.gate_only:
        return 0 if regression['pass'] else 1
    DETAIL['Q1'] = {m: q1(r1[m], m) for m in MODELS}
    proof_text = []
    for item in DETAIL['Q1']['anchor']['majority_proof']:
        proof_text.extend([f'ARTICLE {item["article"]}; {item["task_file"]}:{item["task_line"]}',
                           json.dumps({k: v for k, v in item.items() if k != 'user'}, ensure_ascii=False),
                           item['user'], ''])
    (HERE / 'majority_proof.txt').write_text('\n'.join(proof_text))
    DETAIL['Q2'] = {m: q2(ti[m], m) for m in MODELS}
    DETAIL['Q3'] = {m: q3(r1_data(m, 'ST'), m) for m in MODELS}
    DETAIL['Q4'] = {m: q4(r1_data(m, 'S3D'), m) for m in MODELS}
    q5path = HERE / 'q5_result.json'
    if q5path.exists():
        q5 = json.loads(q5path.read_text())
        DETAIL['Q5'] = q5
        ESTIMATES.extend(q5['estimands'])
    else:
        raise RuntimeError('Q5 computation must finish before final assembly')
    # One consistent model alias column across Q1--Q5; preserve display names separately.
    aliases = {'Qwen3.8-27B': 'anchor', 'gpt-oss-20b': '20b',
               'gpt-oss-120b': '120b', 'Olmo-3-7B-Think': 'olmo'}
    for e in ESTIMATES:
        if e['model'] in aliases:
            e['model_name'] = e['model']
            e['model'] = aliases[e['model']]
    payload = {'implementation': 'B; S514; independent of S513/impl_A',
               'gate_pass': regression['pass'], 'estimates': ESTIMATES,
               'details': DETAIL, 'inputs': INPUTS,
               'software': {'python': __import__('sys').version, 'numpy': np.__version__,
                            'scipy': __import__('scipy').__version__}}
    (HERE / 's5_B.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    keys = ('id', 'model', 'quantity', 'n_articles', 'n_rows', 'point', 'lo', 'hi')
    with (HERE / 's5_B.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(ESTIMATES)
    print('Wrote', len(ESTIMATES), 'estimands to s5_B.json/csv')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
