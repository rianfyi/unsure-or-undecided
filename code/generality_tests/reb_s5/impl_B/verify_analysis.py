#!/usr/bin/env python3
"""Integrity checks for the S514 analysis artifacts, without implementation A."""
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import run_analysis as b

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
checks = []


def check(name, condition):
    assert condition, name
    checks.append(name)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    names = ['s5_B.json', 's5_B.csv', 'gate.json', 'majority_proof.txt', 'q5_result.json']
    before = {name: digest(HERE / name) for name in names}
    for script in ['q5.py', 'run_analysis.py']:
        proc = subprocess.run([sys.executable, str(HERE / script)], cwd=ROOT, text=True, capture_output=True)
        check('rerun succeeds: ' + script, proc.returncode == 0)
    after = {name: digest(HERE / name) for name in names}
    check('all numerical and proof artifacts are byte-identical on rerun', before == after)
    data = json.loads((HERE / 's5_B.json').read_text())
    rows = data['estimates']
    byid = {e['id']: e for e in rows}
    check('unique estimand ids', len(byid) == len(rows))
    check('all requested columns present', all(all(k in e for k in ('id', 'model', 'quantity', 'n_articles', 'n_rows', 'point', 'lo', 'hi')) for e in rows))
    check('all point estimates finite', all(math.isfinite(e['point']) for e in rows))
    check('CI endpoints paired and ordered', all((e['lo'] is None and e['hi'] is None) or e['lo'] <= e['point'] <= e['hi'] for e in rows))
    check('per-cell continuation counts sum correctly', all('n_rows_by_cell' not in e or sum(e['n_rows_by_cell'].values()) == e['n_rows'] for e in rows))
    check('Q2 estimates explicitly descriptive', all(e.get('descriptive') and e['quantity'].startswith('descriptive') for e in rows if e['id'].startswith('Q2.')))
    check('regression gate passes all twelve contrasts', data['gate_pass'] and sum(e.get('gate_pass', False) for e in rows) == 12)
    with (HERE / 's5_B.csv').open() as f:
        csvrows = list(csv.DictReader(f))
    check('CSV has same estimands in same order', [e['id'] for e in csvrows] == [e['id'] for e in rows])
    check('CSV points and intervals equal JSON', all(all((e[k] is None and c[k] == '') or float(c[k]) == e[k] for k in ('point', 'lo', 'hi')) for c, e in zip(csvrows, rows)))
    for m in b.MODELS:
        for arm in b.ARMS:
            shares = [byid[f'Q1.{arm}.{cat}.{m}'] for cat in ('majority', 'minority', 'CONFLICT', 'other')]
            check(f'{m} {arm} answer categories partition denominator', abs(sum(e['point'] for e in shares) - 1) < 1e-12)
        check(f'{m} majority task metadata balanced 24/23', data['details']['Q1'][m]['majority_article_counts'] == {'a1': 24, 'a2': 23})
        check(f'{m} ST supports all four paired intervals on all articles', all(byid[f'Q3.ST.{q}.{m}']['n_articles'] == 47 for q in ('premium', 'directive', 'claim_decision', 'stopping')))
    # Published H5 C1 answer counts independently constrain grading, which the
    # cost-only regression gate cannot check. X includes both and other.
    expected = {
        'anchor': {'NONE': (80, 80, 10), 'NEU': (75, 72, 23), 'CLM': (119, 45, 6), 'DEC': (152, 17, 1)},
        '20b': {'NONE': (76, 68, 23), 'NEU': (72, 71, 24), 'CLM': (93, 61, 13), 'DEC': (111, 43, 13)},
        '120b': {'NONE': (49, 44, 78), 'NEU': (49, 50, 72), 'CLM': (63, 52, 56), 'DEC': (67, 50, 54)}}
    for m, arms in expected.items():
        actual = data['details']['Q2'][m]['C1_counts_all_cells']
        check(m + ' raw C1 grading matches frozen H5 published counts', all(tuple(actual[a][g] for g in ('K', 'O', 'X')) == v for a, v in arms.items()))
    cases = [
        ('**ANSWER: CONFLICT**', False, False, 'CONFLICT'),
        ('ANSWER: a<think>junk</think>\nANSWER: `22,000`<|im_end|>', False, False, '22,000'),
        ('ANSWER: 22,000' + b.FINAL + 'ANSWER: 30,000<|return|>', True, False, '30,000'),
        ('ANSWER: 22,000', True, True, ''),
        ('ANSWER: 22,000', False, True, '')]
    # Qwen requires a closing think tag, including for markdown normalization.
    cases[0] = ('</think>**ANSWER: CONFLICT**', False, False, 'CONFLICT')
    for i, (s, gpt, ti, expected_content) in enumerate(cases):
        check('frozen answer extraction edge case ' + str(i), b.answer_text(s, gpt, ti)[0] == expected_content)
    check('first-word CONFLICT rule', b.grade('CONFLICT: 22,000 and 30,000', '22,000', '30,000') == 'CONFLICT')
    check('both numeric hits remain other in answer shares', b.grade('22,000 or 30,000', '22,000', '30,000') == 'both')
    check('five proof articles include literal passage value verification', len(data['details']['Q1']['anchor']['majority_proof']) == 5 and all(p['physical_passage_literal_check'] for p in data['details']['Q1']['anchor']['majority_proof']))
    check('Qwen S3D mismatch identified as article 2017185', [x['article'] for x in data['details']['Q4']['anchor']['excluded_by_any_component']] == [2017185])
    check('Qwen S3D paired and separate table sets actually differ', byid['Q4.S3D.premium.anchor']['n_articles'] == 45 and byid['Q4.S3D.directive.anchor']['n_articles'] == 46)
    aliases = {'Qwen3.8-27B': 'anchor', 'gpt-oss-20b': '20b',
               'gpt-oss-120b': '120b', 'Olmo-3-7B-Think': 'olmo'}
    q5 = data['details']['Q5']
    q5groups = {f'{s["dataset"]}|{aliases[s["model"]]}|{s["source_arm"]}': s for s in q5['arm_summaries']}
    tr = json.loads((ROOT / 'analysis/reb_tr/tr_A2.json').read_text())['groups']
    check('Q5 includes every model-arm group in tr_A2, without duplicates', len(q5groups) == len(q5['arm_summaries']) and set(q5groups) == set(tr))
    check('Q5 exports one count and one share for every group', len(q5['estimands']) == 2 * len(tr))
    check('Q5 raw-row reconstruction matches tr_A2 switch and settling means',
          all(s['tr_A2_audit']['switches_mean_match'] and s['tr_A2_audit']['settling_mean_match'] for s in q5groups.values()))
    for name, summary in q5groups.items():
        check('Q5 count/share and article cohort consistent: ' + name,
              summary['n_articles'] == tr[name]['switches']['n_articles'] and
              0 <= summary['n_no_switch'] <= summary['n_rows'] and
              summary['share_no_switch'] == summary['n_no_switch'] / summary['n_rows'])
        dataset, model, arm = name.split('|')
        if dataset == 'P3_pooled':
            parts = [q5groups[f'P3_{wording}|{model}|{arm}'] for wording in ('a', 'b')]
            check('Q5 pooled factorial rows equal two wordings: ' + name,
                  all(summary[field] == sum(p[field] for p in parts) for field in ('n_rows', 'n_no_switch')))
    for path, meta in data['inputs'].items():
        check('input unchanged: ' + path, digest(ROOT / path) == meta['sha256'])
    for source in data['details']['Q5']['sources']:
        if 'sha256' in source:
            check('Q5 source unchanged: ' + source['path'], digest(ROOT / source['path']) == source['sha256'])
    for script in ('run_analysis.py', 'q5.py'):
        tree = ast.parse((HERE / script).read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(n.name for n in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or '')
        check('no deriver or prior-analysis imports: ' + script, not any('derive' in name or name in ('tx', 'trace_features') for name in imports))
    out = {'pass': True, 'n_checks': len(checks), 'checks': checks,
           'artifact_sha256': after, 'grading_validation_source': 'notes/H5_TI_SHAREK_FIX_2026-11-08.md:14-19'}
    (HERE / 'verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'PASS: {len(checks)} checks; deterministic rerun; no implementation A access')


if __name__ == '__main__':
    main()
