"""S530 estimands, output tables and descriptive mix curves for implementation B."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter

import numpy as np

FIELDS = ['id', 'model', 'stratum', 'arm', 'condition', 'quantity', 'n_units', 'n_rows', 'point', 'lo', 'hi']


def derive(data, boot, api):
    model = data.model
    estimates, lookup, vectors = [], {}, {}

    def cells(s, a, c):
        return data.rows_for(s, a, c)

    def add(s, a, c, q, values=None, kind='share', scale=1, n_rows=None, point=None):
        ident = f'{model}.{s}.{a}.{c}.{q}'
        assert ident not in lookup, ident
        n_units = {'E': 300, 'N': 150, 'E+N': 450}[s]
        if values is None:
            stat = dict(point=point, lo=None, hi=None)
        else:
            stat = boot.stats(values, kind, scale)
            vectors[ident] = values
        item = dict(id=ident, model=model, stratum=s, arm=a, condition=c, quantity=q,
                    n_units=n_units, n_rows=n_rows, **stat)
        assert n_rows is not None and n_rows > 0
        estimates.append(item)
        lookup[ident] = item
        return item

    failures = {}
    for arm in api.ARMS:
        for cond in ('d2', 'd3r', 'd3w', 'bal'):
            values = data.failure(arm, cond)
            failures[(arm, cond)] = values
            add('E', arm, cond, 'world_failure', values, n_rows=len(cells('E', arm, cond)))
        add('E', arm, 'd3w-d3r', 'world_failure_pp', api.minus(failures[(arm, 'd3w')], failures[(arm, 'd3r')]),
            kind='difference', scale=100, n_rows=len(cells('E', arm, 'bal')))
        add('E', arm, 'bal-d2', 'world_failure_pp', api.minus(failures[(arm, 'bal')], failures[(arm, 'd2')]),
            kind='difference', scale=100, n_rows=len(cells('E', arm, 'bal')) + len(cells('E', arm, 'd2')))

    categories = {'E': ('correct', 'wrong_value', 'abstention', 'BOTH', 'OTHER', 'NONE', 'capped'),
                  'N': ('abstention', 'repeated_value', 'other_value', 'BOTH', 'OTHER', 'NONE', 'capped')}
    counts, rates, means = {}, {}, {}
    for s in ('E', 'N'):
        conds = ('d2', 'd3r', 'd3w', 'bal') if s == 'E' else ('d2', 'd3', 'bal')
        for arm in api.ARMS:
            for cond in conds:
                rows = cells(s, arm, cond)
                tally = Counter(r['category'] for r in rows)
                assert sum(tally.values()) == len(rows) and set(tally) <= set(categories[s])
                counts[(s, arm, cond)] = {q: tally[q] for q in categories[s]}
                for q in categories[s]:
                    values = data.tensor(s, arm, cond, lambda r, q=q: r['category'] == q)
                    rates[(s, arm, cond, q)] = values
                    add(s, arm, cond, q, values, n_rows=len(rows))
                    add(s, arm, cond, q + '_count', point=tally[q], n_rows=len(rows))
                if s == 'N':
                    values = data.tensor(s, arm, cond, lambda r: r['category'] in ('repeated_value', 'other_value'))
                    rates[(s, arm, cond, 'committed_value')] = values
                    add(s, arm, cond, 'committed_value', values, n_rows=len(rows))
                    add(s, arm, cond, 'committed_value_count', point=tally['repeated_value'] + tally['other_value'], n_rows=len(rows))
                for token in ('completion_tokens', 'reasoning_tokens'):
                    values = data.tensor(s, arm, cond, lambda r, token=token: r[token])
                    val = float(np.mean([values[(g, s)].mean() for g in api.GENS]))
                    means[(s, arm, cond, token)] = val
                    add(s, arm, cond, 'mean_' + token, point=val, n_rows=len(rows))

    for cond in ('d2', 'd3'):
        rows = cells('N', 'ET', cond)
        values = data.tensor('N', 'ET', cond, lambda r: r['effective_class'] == 'CONFLICT')
        add('N', 'ET', cond, 'CONFLICT', values, n_rows=len(rows))
        add('N', 'ET', cond, 'CONFLICT_count', point=sum(r['effective_class'] == 'CONFLICT' for r in rows), n_rows=len(rows))

    for cond in ('d2', 'bal'):
        for s in ('E', 'N', 'E+N'):
            strata = ('E', 'N') if s == 'E+N' else (s,)
            for arm in api.ARMS:
                values = {}
                for ss in strata:
                    values.update(api.minus(api.logcost(data, arm, cond, ss), api.logcost(data, 'U', cond, ss)))
                n_rows = sum(len(cells(ss, aa, cond)) for ss in strata for aa in set((arm, 'U')))
                add(s, 'U' if arm == 'U' else arm + '/U', cond,
                    'cost_vs_U' if arm == 'U' else 'cost_ratio', values, kind='ratio', n_rows=n_rows)
            values = {}
            for ss in strata:
                values.update(api.minus(api.logcost(data, 'ET', cond, ss), api.logcost(data, 'AB', cond, ss)))
            add(s, 'ET/AB', cond, 'cost_ratio', values, kind='ratio',
                n_rows=sum(len(cells(ss, aa, cond)) for ss in strata for aa in ('ET', 'AB')))
        for s, quantity in (('E', 'wrong_value'), ('E', 'abstention'), ('N', 'abstention'), ('N', 'committed_value')):
            values = api.minus(rates[(s, 'ET', cond, quantity)], rates[(s, 'AB', cond, quantity)])
            add(s, 'ET-AB', cond, quantity + '_pp', values, kind='difference', scale=100,
                n_rows=len(cells(s, 'ET', cond)) + len(cells(s, 'AB', cond)))

    for s in ('E', 'N'):
        for arm in api.ARMS:
            for cond in (('d3r', 'd3w') if s == 'E' else ('d3',)):
                add(s, arm, cond + '/d2', 'cost_ratio',
                    api.minus(api.logcost(data, arm, cond, s), api.logcost(data, arm, 'd2', s)), kind='ratio',
                    n_rows=len(cells(s, arm, cond)) + len(cells(s, arm, 'd2')))

    def get(s, a, c, q):
        return lookup[f'{model}.{s}.{a}.{c}.{q}']

    readings = {}
    for arm in api.ARMS:
        k1 = get('E', arm, 'd3w-d3r', 'world_failure_pp')
        change = get('E', arm, 'bal-d2', 'world_failure_pp')
        passes = -10 <= k1['lo'] <= 0 <= k1['hi'] <= 10
        if passes and change['hi'] <= 10:
            label = 'uses the evidence rather than the count'
        elif passes:
            label = 'does not follow the count, but fails more with a third claim'
        elif k1['lo'] > 10:
            label = 'follows the count'
        else:
            label = 'mixed'
        readings[arm] = {'label': label, 'K1_pass': passes, 'A1_pass': change['hi'] <= 10}

    comparisons = {}
    for cond in ('d2', 'bal'):
        cost = get('E+N', 'ET/AB', cond, 'cost_ratio')
        wrong = get('E', 'ET-AB', cond, 'wrong_value_pp')
        abstain = get('E', 'ET-AB', cond, 'abstention_pp')
        comparisons[cond] = {'ET_costs_less_at_equal_or_better_accuracy': cost['hi'] < 1 and wrong['lo'] <= 0 and abstain['lo'] <= 0,
                             'AB_cheaper': cost['lo'] > 1,
                             'AB_lower_wrong_value': wrong['lo'] > 0,
                             'AB_lower_unnecessary_abstention': abstain['lo'] > 0}

    mix = []
    crossings = {}
    for cond in ('d2', 'bal'):
        endpoints = {}
        for arm in api.ARMS:
            endpoints[arm] = {
                'completion_tokens': (means[('E', arm, cond, 'completion_tokens')], means[('N', arm, cond, 'completion_tokens')]),
                'wrong_commitments': (get('E', arm, cond, 'wrong_value')['point'], get('N', arm, cond, 'committed_value')['point']),
                'unnecessary_abstentions': (get('E', arm, cond, 'abstention')['point'], 0.0)}
            for i in range(101):
                p = i / 100
                mix.append(dict(model=model, arm=arm, condition=cond, p=p,
                                **{q: (1-p)*ends[0] + p*ends[1] for q, ends in endpoints[arm].items()}))
        crossings[cond] = {}
        for q in endpoints['ET']:
            e0, e1 = endpoints['ET'][q]
            a0, a1 = endpoints['AB'][q]
            d0, d1 = e0-a0, e1-a1
            slope = d1-d0
            root = None if slope == 0 else -d0/slope
            crossings[cond][q] = {'ET_minus_AB_at_p0': d0, 'ET_minus_AB_at_p1': d1,
                                  'p': root if root is not None and 0 <= root <= 1 else None,
                                  'identical_all_p': d0 == 0 and d1 == 0}

    slots = []
    for s, cond in (('E', 'd3r'), ('E', 'd3w'), ('N', 'd3')):
        for g in ('ALL',) + api.GENS:
            selected = [t for t in data.tasks.values() if t['meta']['arm'] == 'U' and t['meta']['stratum'] == s
                        and t['meta']['s530']['condition'] == cond and (g == 'ALL' or t['meta']['generator'] == g)]
            slot_counts = Counter(t['meta']['s530']['added_doc_idx'] + 1 for t in selected)
            doc_counts = sorted({len(re.findall(r'^Document [0-9]+\.', t['user'], re.M)) for t in selected})
            assert all(0 <= t['meta']['s530']['added_doc_idx'] < len(re.findall(r'^Document [0-9]+\.', t['user'], re.M)) for t in selected)
            seeds = sorted({t['meta']['s530']['insertion_seed'] for t in selected})
            slots.append(dict(stratum=s, condition=cond, generator=g, n_prompts=len(selected),
                              insertion_seeds=seeds, document_counts=doc_counts, counts={str(i): slot_counts[i] for i in range(1, 10)}))
            # Same stimuli across arms: no arm-specific insertion confounding.
            for task in selected:
                matches = [t for t in data.tasks.values() if t['meta']['stratum'] == s
                           and t['meta']['s530']['condition'] == cond
                           and t['doc'] == task['doc'] and t['meta']['generator'] == task['meta']['generator']
                           and t['meta'].get('twin') == task['meta'].get('twin')]
                assert len(matches) == 3
                assert len({(t['user'], t['meta']['s530']['added_doc_idx']) for t in matches}) == 1

    audit_cells = []
    for s in ('E', 'N'):
        for arm in api.ARMS:
            for cond in data.conditions[s]:
                for g in ('ALL',) + api.GENS:
                    rows = [r for r in cells(s, arm, cond) if g == 'ALL' or r['generator'] == g]
                    audit_cells.append(dict(generator=g, stratum=s, arm=arm, condition=cond,
                                            n_units=({'E': 300, 'N': 150}[s] if g == 'ALL' else {'E': 100, 'N': 50}[s]),
                                            n_rows=len(rows), capped=sum(r['cap'] for r in rows),
                                            unclosed=sum(r['think_closed'] is not True for r in rows),
                                            classes=dict(Counter(r['category'] for r in rows)),
                                            raw_classes=dict(Counter(r['cls'] for r in rows))))
    # Per-row category audit retains frozen labels; no post hoc sensitivity is run.
    graded_path = api.HERE / f'graded_{model}_B.jsonl'
    with graded_path.open('w') as f:
        for record in sorted(data.records.values(), key=lambda r: r['source_line']):
            f.write(json.dumps({k: v for k, v in record.items() if k != 'content'}, sort_keys=True) + '\n')

    return dict(model=model, provenance=data.provenance, estimands=estimates,
                K1_readings=readings, K5_readings=comparisons, mix_curves=mix, mix_crossings=crossings,
                insertion_slots=slots, cell_audit=audit_cells, graded_path=str(graded_path.relative_to(api.ROOT)))


def run(models, gate, api):
    outputs = []
    for model in models:
        data = api.Dataset(model, 'kb')
        boot = api.Bootstrap(data)
        outputs.append(derive(data, boot, api))
        print('S530', model, 'estimands', len(outputs[-1]['estimands']), 'readings', outputs[-1]['K1_readings'], flush=True)
    estimates = [x for out in outputs for x in out['estimands']]
    estimates.sort(key=lambda r: r['id'])
    assert len({r['id'] for r in estimates}) == len(estimates)
    with (api.HERE / 'kb_B.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(estimates)
    mix = [x for out in outputs for x in out.pop('mix_curves')]
    with (api.HERE / 'mix_curve_B.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'arm', 'condition', 'p', 'completion_tokens', 'wrong_commitments', 'unnecessary_abstentions'])
        writer.writeheader()
        writer.writerows(mix)
    api.dump(api.HERE / 'input_verification_B.json', {x['model']: x['provenance'] for x in outputs})
    coverage = ('120b only; anchor and 20b LOST (no rows)' if set(models) == {'120b'} else 'derived models: ' + ', '.join(models))
    payload = dict(status='COMPLETE' if set(models) == set(api.GATE_EXPECTED) else 'PARTIAL', coverage=coverage, regression_gate=gate,
                   analysis=dict(bootstrap='NumPy default_rng(3500)', draws=api.NBOOT,
                                 draw_order='draw, G1/G2/G3, E/N', unit_order='lexicographic E meta.twin_id; N meta.s530.item_id or task.doc fallback',
                                 intervals='percentile shares; basic differences and log ratios', differences='percentage points',
                                 pooled_weights='E 2/3 and N 1/3 within each generator; generators equally',
                                 capped='own class; incorrect; retained for costs', post_hoc_relabel=False),
                   source_hashes={str(p.relative_to(api.ROOT)): api.sha(p) for p in (api.AMEND1, api.AMEND2, api.RULING, api.AMEND3, api.RULING_S538)},
                   models=outputs, estimands=estimates)
    api.dump(api.HERE / 'kb_B.json', payload)
    validation = api.load_module('kb_B_validation', api.HERE / 'validate_outputs_B.py')
    validation.validate(payload, api)
    report = api.load_module('kb_B_report', api.HERE / 'report_kb_B.py')
    report.write_report(payload, api)
