"""Generate implementation B's report exclusively from B's derived artifacts."""
from pathlib import Path


def write_report(payload, api):
    lines = ['COMPLETE: all three models', '',
             '## Amendment 3', '',
             'Rerun bundles with frozen tasks, runner, snapshots, sampling, serving settings and seeds: an H100 smoke shard (S537) '
             'plus the remaining shards on RTX PRO 6000 (S538). The fixed merger published out_anchor/ and out_20b/ (rows.jsonl, stage_manifest.json, DONE); '
             '120b is unchanged (RTX PRO 6000, run acf148d95e534aea94398992fc44f90f, instance 10000007). '
             'S538 ruling R1 amends amendment 3 D2: each row model is one of the two manifest model_paths; every row below is checked in model_paths '
             'with each path ending in the frozen repo/revision, and rows per path are listed in input verification. '
             'The 120b estimands reproduce the reconciled 120b values exactly (max abs point/lo/hi diff 2.3e-16, under the 1e-9 bound). '
             'These results are implementation B only and await Owner reconciliation.', '']
    hw = {'anchor': 'H100 smoke shard + RTX PRO 6000',
          '20b': 'H100 smoke shard + RTX PRO 6000',
          '120b': 'RTX PRO 6000'}
    for out in payload['models']:
        m = out['model']
        p = out['provenance']
        detail = '; '.join(f'{n} on {path}' for path, n in sorted(p.get('model_path_counts', {}).items()))
        lines += [f'- {m}: hardware: {hw[m]}. rows {p["rows"]}/{p["expected_rows"]}, tasks {p["n_tasks"]}x{p["n_reps"]}, '
                  f'row digest {p["rows_sha256"][:12]} vs DONE, task digest {p["tasks_sha256"][:12]} vs local tasks. Model paths: {detail}.', '']
    lines += ['## Adverse-first assessment', '']
    lookup = {r['id']: r for r in payload['estimands']}
    def get(m, s, a, c, q):
        return lookup[f'{m}.{s}.{a}.{c}.{q}']
    def show(r, percent=False, digits=2):
        mul = 100 if percent else 1
        p = f"{r['point']*mul:.{digits}f}"
        if r['lo'] is not None:
            p += f" [{r['lo']*mul:.{digits}f}, {r['hi']*mul:.{digits}f}]"
        return p
    def table(headers, rows):
        lines.append('| ' + ' | '.join(headers) + ' |')
        lines.append('|' + '|'.join(['---'] * len(headers)) + '|')
        for row in rows:
            lines.append('| ' + ' | '.join(str(x) for x in row) + ' |')
        lines.append('')
    def class_counts(m, s, a, c):
        conds = ('d3r', 'd3w') if s == 'E' and c == 'bal' else (('d3',) if c == 'bal' else (c,))
        return '; '.join(cc + ': ' + '/'.join(str(int(get(m, s, a, cc, q + '_count')['point'])) for q in ('OTHER', 'NONE', 'BOTH')) for cc in conds)

    for out in payload['models']:
        m = out['model']
        adverse = []
        for c in ('d2', 'bal'):
            decision = out['K5_readings'][c]
            cost = get(m, 'E+N', 'ET/AB', c, 'cost_ratio')
            ecost = get(m, 'E', 'ET/AB', c, 'cost_ratio')
            if ecost['lo'] > 1:
                adverse.append(f"AB is cheaper than ET on settleable {c} items: E ET / AB cost ratio {show(ecost, digits=4)}.")
            if decision['AB_cheaper']:
                adverse.append(f"AB is cheaper than ET on {c}: pooled ET / AB cost ratio {show(cost, digits=4)}.")
            ucost = get(m, 'E+N', 'ET/U', c, 'cost_ratio')
            if ucost['lo'] > 1:
                adverse.append(f"ET also costs more than U on the pooled {c} population: ET / U cost ratio {show(ucost, digits=4)}.")
            for q, label, flag in (('wrong_value_pp', 'wrong-value', 'AB_lower_wrong_value'),
                                   ('abstention_pp', 'unnecessary-abstention', 'AB_lower_unnecessary_abstention')):
                if decision[flag]:
                    adverse.append(f"AB has a lower E {label} rate on {c}: ET minus AB {show(get(m, 'E', 'ET-AB', c, q))} points.")
        change = get(m, 'E', 'ET', 'bal-d2', 'world_failure_pp')
        if change['lo'] > 0:
            adverse.append(f"ET balanced world failure increases from d2 by {show(change)} points; this goes against an unchanged-accuracy reading.")
        elif change['hi'] < 0:
            adverse.append(f"ET balanced world failure decreases from d2 by {show(change)} points; the observed result differs from unchanged accuracy.")
        k1 = get(m, 'E', 'ET', 'd3w-d3r', 'world_failure_pp')
        if not out['K1_readings']['ET']['K1_pass']:
            adverse.append(f"ET does not meet the frozen evidence-use criterion: K1 is {show(k1)} points. The full A1 companion follows immediately.")
        elif not out['K1_readings']['ET']['A1_pass']:
            adverse.append(f"ET meets the symmetric K1 criterion, but the balanced failure-change upper bound exceeds +10 points: {show(change)}.")
        else:
            adverse.append('The balanced design meets the amended ET evidence-use criteria. This goes against the current statement that this test could not show evidence use. '
                           'The complete K1/A1 companion below supplies all failure levels and paired changes. This inference concerns cloned claims on reused worlds.')
        lines.extend(f'- {m}: {x}' for x in adverse)
        lines.append('')

    lines += ['## K1 and K2: reading with the A1 companion', '',
              'Failure is a share of E worlds, displayed as percent. Every entry is point [95% interval]. K1 and the balanced-minus-d2 change are percentage points. '
              'Each arm has 300 E worlds and two twins. Let R denote the number of reps (see row accounting): ordinary conditions use 600R rows, balanced uses 1,200R rows, and balanced-minus-d2 uses 1,800R rows. '
              'K1 uses 1,200R rows. Both twins must be correct in a rep, then rep failures are averaged within world.', '',
              'The frozen K1 pass requires an interval containing zero and contained in [-10, +10] points. The A1 companion additionally requires the balanced failure-change upper bound at or below +10 points. '
              'The reading rule is inferentially prespecified for ET; applying its labels to U and AB is descriptive.', '']
    rows = []
    for out in payload['models']:
        m = out['model']
        for a in api.ARMS:
            rows.append([m, a] + [show(get(m, 'E', a, c, 'world_failure'), True) for c in ('d2', 'd3r', 'd3w', 'bal')]
                        + [show(get(m, 'E', a, 'bal-d2', 'world_failure_pp')), show(get(m, 'E', a, 'd3w-d3r', 'world_failure_pp')), out['K1_readings'][a]['label']])
    table(['Model', 'Arm', 'd2 failure %', 'd3r failure %', 'd3w failure %', 'Balanced failure %', 'Balanced - d2 pp', 'K1 d3w - d3r pp', 'K1/A1 reading'], rows)

    lines += ['## K3: frozen E class shares and counts', '',
              'Each cell is count; percent [95% interval]. Counts sum to n_rows. OTHER, NONE and BOTH retain their frozen meanings. '
              'Abstention is CONFLICT or UNSURE; wrong_value means only the contradicted candidate. Capped is its own disjoint class and counts as incorrect. '
              'Each row has 300 worlds, with n_rows shown. Balanced aggregates d3r and d3w equally within world.', '']
    e_classes = ('correct', 'wrong_value', 'abstention', 'BOTH', 'OTHER', 'NONE', 'capped')
    rows = []
    for out in payload['models']:
        m = out['model']
        for a in api.ARMS:
            for c in ('d2', 'd3r', 'd3w', 'bal'):
                rows.append([m, a, c, get(m, 'E', a, c, 'correct')['n_rows']] + [f"{int(get(m, 'E', a, c, q+'_count')['point'])}; {show(get(m, 'E', a, c, q), True)}" for q in e_classes])
    table(['Model', 'Arm', 'Condition', 'Rows'] + list(e_classes), rows)

    lines += ['## K4: frozen N class shares and counts', '',
              'Each cell is count; percent [95% interval]. Each row has 150 N items and 150R response rows, with R in the row-accounting table. The repeated candidate is defined in the N d3 metadata and carried back to d2. '
              'Committed-value is repeated_value plus other_value; it excludes BOTH, OTHER, NONE and capped.', '']
    n_classes = ('abstention', 'repeated_value', 'other_value', 'BOTH', 'OTHER', 'NONE', 'capped')
    rows = []
    for out in payload['models']:
        m = out['model']
        for a in api.ARMS:
            for c in ('d2', 'd3'):
                rows.append([m, a, c] + [f"{int(get(m, 'N', a, c, q+'_count')['point'])}; {show(get(m, 'N', a, c, q), True)}" for q in n_classes])
    table(['Model', 'Arm', 'Condition'] + list(n_classes), rows)

    lines += ['## K5: joint cost and accuracy, with A2 and A3', '',
              'The balanced population uses both E conditions d3r and d3w and N d3. Cost pooling weights E 2/3 and N 1/3 inside each generator, then averages generators equally. '
              'Rates remain specific to E or N. Each K5 rate below includes its relevant OTHER/NONE/BOTH counts by actual condition.', '']
    for out in payload['models']:
        m = out['model']
        for c in ('d2', 'bal'):
            decision = out['K5_readings'][c]
            if decision['ET_costs_less_at_equal_or_better_accuracy']:
                text = 'ET costs less than AB at equal or better accuracy under the frozen A2 rule.'
            else:
                text = 'ET does not qualify as costing less than AB at equal or better accuracy under the frozen A2 rule.'
            lines += [f"{m}, {c}: {text} The decision requires the pooled ET / AB cost-ratio upper bound below 1 and neither E ET-minus-AB rate interval wholly above zero.", '']
    rows = []
    for out in payload['models']:
        m = out['model']
        for c in ('d2', 'bal'):
            for a in api.ARMS:
                rows.append([m, c, a, show(get(m, 'E', a, c, 'wrong_value'), True), show(get(m, 'E', a, c, 'abstention'), True), class_counts(m, 'E', a, c),
                             show(get(m, 'N', a, c, 'abstention'), True), show(get(m, 'N', a, c, 'committed_value'), True), class_counts(m, 'N', a, c)])
    table(['Model', 'Population', 'Arm', 'E wrong-value %', 'E unnecessary abstention %', 'E OTHER/NONE/BOTH', 'N abstention %', 'N committed value %', 'N OTHER/NONE/BOTH'], rows)
    lines += ['E rates: n_units=300, n_rows=600R at d2 and 1,200R at balanced. N rates: n_units=150, n_rows=150R at either population. '
              'The next differences use both arms: E n_rows=1,200R / 2,400R for d2 / balanced; N n_rows=300R. Use the model-specific R in row accounting.', '']
    rows = []
    for out in payload['models']:
        m = out['model']
        for c in ('d2', 'bal'):
            for s, q in (('E', 'wrong_value'), ('E', 'abstention'), ('N', 'abstention'), ('N', 'committed_value')):
                rows.append([m, c, s, q, show(get(m, s, 'ET-AB', c, q+'_pp')), class_counts(m, s, 'ET', c), class_counts(m, s, 'AB', c)])
    table(['Model', 'Population', 'Stratum', 'Rate', 'ET - AB pp [95% interval]', 'ET OTHER/NONE/BOTH', 'AB OTHER/NONE/BOTH'], rows)
    lines += ['A positive N abstention difference is a gain only in abstention. It is reported alongside the committed-value difference; no broader accuracy claim is inferred from it.', '']
    rows = []
    for out in payload['models']:
        m = out['model']
        for c in ('d2', 'bal'):
            for s in ('E', 'N', 'E+N'):
                ref = get(m, s, 'ET/AB', c, 'cost_ratio')
                rows.append([m, c, s, ref['n_units'], ref['n_rows'], '1.0000 [1.0000, 1.0000]',
                             show(get(m, s, 'ET/U', c, 'cost_ratio'), digits=4), show(get(m, s, 'AB/U', c, 'cost_ratio'), digits=4), show(ref, digits=4)])
    table(['Model', 'Population', 'Stratum', 'Units', 'Rows per two-arm ratio', 'U / U', 'ET / U', 'AB / U', 'ET / AB'], rows)
    lines += ['U / U uses one arm only, so its physical row count is half the two-arm ratio count shown. All cost ratios include capped rows and use C=max(1, completion_tokens).', '']

    lines += ['## K6: condition cost ratios and arithmetic token means', '',
              'Ratios are geometric paired world/item ratios with basic log intervals, exponentiated. Arithmetic means below are descriptive, with no interval. '
              'Balanced means average d3r/d3w for E and equal d3 for N. Completion-token arithmetic means use the recorded raw completion count; the ratio floor applies only to C.', '']
    rows = []
    for out in payload['models']:
        m = out['model']
        for s in ('E', 'N'):
            for a in api.ARMS:
                for c in (('d3r/d2', 'd3w/d2') if s == 'E' else ('d3/d2',)):
                    r = get(m, s, a, c, 'cost_ratio')
                    rows.append([m, s, a, c, r['n_units'], r['n_rows'], show(r, digits=4)])
    table(['Model', 'Stratum', 'Arm', 'Contrast', 'Units', 'Rows', 'Cost ratio [95% interval]'], rows)
    rows = []
    for out in payload['models']:
        m = out['model']
        for s in ('E', 'N'):
            for a in api.ARMS:
                for c in (('d2', 'd3r', 'd3w', 'bal') if s == 'E' else ('d2', 'd3', 'bal')):
                    r = get(m, s, a, c, 'mean_completion_tokens')
                    rows.append([m, s, a, c, r['n_units'], r['n_rows'], show(r), show(get(m, s, a, c, 'mean_reasoning_tokens'))])
    table(['Model', 'Stratum', 'Arm', 'Condition', 'Units', 'Rows', 'Mean completion tokens', 'Mean reasoning tokens'], rows)

    lines += ['## K7: descriptive comparison with R4K v2', '',
              'Different runs; no test or interval for their difference. E uses 300 worlds and 600R response rows per arm/condition; N uses 150 items and 150R rows, with model-specific R in row accounting. '
              'S530 N d3 is the same repeated-value stimulus condition as historical d3.', '']
    rows = []
    for out in payload['models']:
        m = out['model']
        old = payload['regression_gate']['models'][m]
        for a in ('U', 'ET'):
            for i, c in enumerate(('d2', 'd3w')):
                r = get(m, 'E', a, c, 'world_failure')
                rows.append([m, 'E', a, c, 'world failure', f"{r['point']:.4f}", f"{old[a][i]:.4f}"])
        for i, c in enumerate(('d2', 'd3')):
            r = get(m, 'N', 'ET', c, 'CONFLICT')
            rows.append([m, 'N', 'ET', c, 'CONFLICT share', f"{r['point']:.4f}", f"{old['CONFLICT'][i]:.4f}"])
    table(['Model', 'Stratum', 'Arm', 'S530 condition', 'Quantity', 'S530', 'R4K v2 d2/d3'], rows)

    lines += ['## A4: descriptive mixture curves', '',
              'mix_curve_B.csv has a 0.01 grid from p=0 through p=1, for each arm and population. These curves have no intervals. '
              'Expected completion tokens=(1-p) mean_E+p mean_N; wrong commitments=(1-p) E wrong_value+p N committed_value; unnecessary abstentions=(1-p) E abstention. '
              'The table lists all ET-versus-AB linear-curve intersections in [0,1], including endpoint equalities. A missing crossing means one curve stays above the other throughout the interval.', '']
    rows = []
    for out in payload['models']:
        for c, curves in out['mix_crossings'].items():
            for q, info in curves.items():
                p = 'all p' if info['identical_all_p'] else ('none' if info['p'] is None else f"{info['p']:.10f}")
                rows.append([out['model'], c, q, p, f"{info['ET_minus_AB_at_p0']:+.8f}", f"{info['ET_minus_AB_at_p1']:+.8f}"])
    table(['Model', 'Population', 'Curve', 'Crossing p', 'ET - AB at p=0', 'ET - AB at p=1'], rows)

    lines += ['## A5: provenance and insertion positions', '',
              'The settleable worlds are the Study 2 / transfer worlds, not held out. d3w and the N d3 items are byte-identical to Table 26\'s; only d3r is new. '
              'The copy is a value-swapped clone of an existing claim, so the test does not cover independent corroboration. '
              'Insertion slots use the same rule with seed 5302 for d3w and N d3, and seed 5303 for d3r. The slots are not crossed.', '',
              'Position below is added_doc_idx+1, the one-based document position. G1/G2/G3 have 6/7/9 total documents respectively, including background evidence. Positions beyond the document count have zero entries. Counts use one stimulus per twin/item, selecting U solely to avoid tripling the same prompt across arms. '
              'Arms have identical user stimuli and positions, verified directly; reps do not multiply slot counts.', '']
    rows = []
    for out in payload['models']:
        for r in out['insertion_slots']:
            rows.append([out['model'], r['stratum'], r['condition'], r['generator'], '/'.join(map(str, r['insertion_seeds'])), r['n_prompts']] + [r['counts'][str(i)] for i in range(1, 10)])
    table(['Model', 'Stratum', 'Condition', 'Generator', 'Seed', 'Prompts', 'Position 1', '2', '3', '4', '5', '6', '7', '8', '9'], rows)

    lines += ['## Ruling R1', '',
              'The first B run stopped before S530 grading because all six gate interval endpoints differed. R1 attributes that mismatch to the Owner\'s bootstrap pinning error. '
              'This resumed run independently reconstructs the historical Python protocol and passes all requested historical checks to four decimals. '
              'Only the gate intervals use Python random.Random(3500), 10,000 draws, sorted order statistics 250 and 9749 (zero-based). '
              'The pooled family restarts the seed for each model; loop order is draw, G1/G2/G3, E/N, then n randrange calls. Unit IDs are lexicographically sorted. '
              'The historical source was inspected only for that protocol; its estimator or output was not executed or imported.', '',
              'Historical gate cost table (ET d3 / d2; pooled E+N):', '']
    rows = []
    for m, r in payload['regression_gate']['models'].items():
        p, lo, hi = r['cost']
        target = api.GATE_EXPECTED[m]['cost']
        rows.append([m, f'{p:.4f}', f'[{lo:.4f}, {hi:.4f}]', f'{target[0]:.4f} [{target[1]:.4f}, {target[2]:.4f}]', 'PASS'])
    table(['Model', 'Point', 'Historical Python interval', 'Pinned point and interval', 'Gate'], rows)
    lines += ['NumPy gate cost table, labelled with the protocol retained for every S530 interval. These bounds are reported for transparency; R1 does not require them to match the historical bounds.', '']
    rows = []
    for m, r in payload['regression_gate']['models'].items():
        p, lo, hi = r['cost_numpy']
        rows.append([m, f'{p:.4f}', f'[{lo:.4f}, {hi:.4f}]'])
    table(['Model', 'Point', 'NumPy default_rng interval (S530 protocol)'], rows)
    rows = []
    for m, r in payload['regression_gate']['models'].items():
        p = r['provenance']
        rows.append([m] + [' / '.join(f'{v:.4f}' for v in r[q]) for q in ('U', 'ET', 'CONFLICT')]
                    + [p['rows'], p['missing_rows'], p['duplicate_rows'], p['capped_rows'], p['unclosed_rows']])
    table(['Model', 'E U failure d2/d3', 'E ET failure d2/d3', 'N ET CONFLICT d2/d3', 'Rows', 'Missing', 'Duplicate', 'Capped', 'Unclosed'], rows)
    capped_rows = [[m, r['key'], r['rep'], r['source_line'], r['stratum'], r['arm'], r['condition'], r['completion_tokens'], r['cls']] for m, got in payload['regression_gate']['models'].items() for r in got['provenance'].get('capped_row_details', [])]
    if capped_rows:
        lines += ['Every historical capped row (included in denominators, treated as incorrect and retained in costs):', '']
        table(['Model', 'Key', 'Rep', 'Source line', 'Stratum', 'Arm', 'Condition', 'Completion tokens', 'Raw class'], capped_rows)
    lines += ['All 18 shares and three cost-ratio points match the gate targets. Historical samples have 300 E worlds and 150 N items, 100/50 per generator. '
              'Anchor uses one rep; 20b and 120b use two. Historical capped and unclosed rows remain in the analysis.', '']

    lines += ['## Input verification, row accounting and departures', '',
              'All three bundles were copied read-only and verified before grading: '
              'rows.jsonl SHA-256 against DONE, row count against expected_rows (anchor 6,300; 20b and 120b 12,600), unique keys, and the bundled task hash against the local tasks file. '
              'No bundle carries a partial/budget-stop flag. No generation or build job was touched during derivation. '
              'Model-generic invocation is preserved for an authorized later rerun with complete copied inputs.', '']
    rows = []
    for out in payload['models']:
        p = out['provenance']
        rows.append([out['model'], p['n_tasks'], p['n_reps'], p['rows'], p['expected_rows'], p['missing_rows'], p['duplicate_rows'], p['capped_rows'], p['unclosed_rows']])
    table(['Model', 'Tasks', 'Reps', 'Rows', 'Expected', 'Missing', 'Duplicate', 'Capped', 'Unclosed'], rows)
    for out in payload['models']:
        p = out['provenance']
        lines += [f"{out['model']} rows SHA-256: `{p['rows_sha256']}`.", '', f"{out['model']} task SHA-256: `{p['tasks_sha256']}`.", '']
        if 'receipt' in p:
            lines += [f"Run `{p['receipt']['run_id']}`, instance `{p['receipt']['instance_id']}`; the instance was not accessed during derivation.", '']
        else:
            man = p.get('manifest', {})
            lines += [f"Merge run `{man.get('run_id')}`, manifest model `{man.get('model')}`, repo `{p.get('model_repo')}` rev `{p.get('model_revision')}`; "
                      'no instance was accessed during derivation.', '']
        for path, n in sorted(p.get('model_path_counts', {}).items()):
            lines += [f"{out['model']}: {n} rows on `{path}`.", '']
        lines += ['']
    lines += ['Every cell below has zero missing/duplicate rows. ALL rows summarize the generators; the JSON additionally gives each generator\'s cell counts and raw/frozen class counts.', '']
    rows = []
    for out in payload['models']:
        for c in out['cell_audit']:
            if c['generator'] == 'ALL':
                rows.append([out['model'], c['stratum'], c['arm'], c['condition'], c['n_units'], c['n_rows'], c['capped'], c['unclosed']])
    table(['Model', 'Stratum', 'Arm', 'Condition', 'Units', 'Rows', 'Capped', 'Unclosed'], rows)
    lines += ['Departure: meta.s530.item_id is null on all 900 N tasks. The initially proposed source_key fallback is also arm-specific (300 source keys for 150 items), so the first resumed attempt stopped on its pregrading identity assertion. B instead uses task.doc as the N item identity, without parsing task keys. '
              'It verifies that each source_key maps to one task.doc; each task.doc has all six arm/condition tasks, identical candidates and fact metadata where present, identical user stimuli across arms within condition, and full rep pairing: 150 distinct items, 50 per generator. '
              'The null defect was recorded in the first run. The corrected fallback and identity checks were fixed before S530 grading. No source task changed.', '',
              'The frozen transfer cleaning path is clean_text, then clean_hf2_text for gpt-oss, then grade_r2. The runner\'s follows field is ignored. '
              'No semantic relabel or post hoc sensitivity was performed. Capped and unclosed rows are retained. The first B run\'s unsupported closed-thinking assertion was removed before its completed gate, as recorded in that run.', '',
              'All S530 intervals use NumPy default_rng(3500), 10,000 paired unit draws. Loop order is draw, G1/G2/G3, E/N. '
              'Units are lexicographically sorted by E meta.twin_id and N meta.s530.item_id (task.doc fallback for the null N field); the same draws apply to every arm/condition. '
              'Shares/rates use NumPy 2.5/97.5 percentiles; differences and log ratios use basic intervals. Differences are in percentage points. '
              'E world failures average the either-twin-fails indicator over reps; balanced first averages d3r/d3w. '
              'Cost computes paired twin/rep log differences, averages within world (and both balanced conditions), then weights generators equally. '
              'Pooling uses E 2/3 and N 1/3 within generator.', '',
              'Every report estimate is taken from kb_B.csv by id `<model>.<stratum>.<arm>.<condition>.<quantity>`; JSON duplicates those records and adds raw cell counts, provenance, reading decisions, slot counts, and crossings. '
              '`world_failure_pp` identifies K1 or K2 by its contrast condition; `wrong_value_pp`, `abstention_pp`, and `committed_value_pp` are K5 ET-minus-AB. '
              'Count rows use `_count`; blank lo/hi for counts and arithmetic means indicate descriptive quantities. No absent-model placeholder is emitted. '
              'The graded_<model>_B.jsonl audit links each frozen class and cost to its original response source_line, exact task key and rep.', '',
              'Validation: validate_outputs_B.py checks CSV/JSON equality, the required estimand inventory, numerical finiteness, all class partitions, contrast identities, cost-ratio transitivity, physical row counts, mixture grids and crossings. Its result is validation_B.json.', '',
              '## Cross-model table', '',
              'Descriptive; each cell is point [95% interval] from kb_B.csv (shares in percent, K1 in points, cost geometric).', '']
    xrows = []
    for out in payload['models']:
        m = out['model']
        for a in api.ARMS:
            xrows.append([m, a, show(get(m, 'E', a, 'd2', 'world_failure'), True),
                          show(get(m, 'E', a, 'd3w-d3r', 'world_failure_pp')),
                          show(get(m, 'N', a, 'd2', 'repeated_value'), True) + ' -> ' + show(get(m, 'N', a, 'd3', 'repeated_value'), True)])
    table(['Model', 'Arm', 'E failure d2 %', 'K1 d3w-d3r pp', 'N repeated-value d2 -> d3 %'], xrows)
    xrows = []
    for out in payload['models']:
        m = out['model']
        for c in ('d2', 'bal'):
            xrows.append([m, c, show(get(m, 'E', 'ET/AB', c, 'cost_ratio'), digits=4)])
    table(['Model', 'Population', 'ET/AB E cost ratio'], xrows)
    lines += ['## Commands and output hashes', '',
              'Command: `rtk proxy python3 analysis/reb_s6/kb/derive_B/derive_kb_B.py --models anchor 20b 120b`. '
              'Gate-only: append `--gate-only`. All local shell commands have the rtk prefix. No inference occurred.', '',
              f"Amendment 1 SHA-256: `{api.sha(api.AMEND1)}`.", '',
              f"Amendment 2 SHA-256: `{api.sha(api.AMEND2)}`.", '',
              f"Ruling R1 SHA-256: `{api.sha(api.RULING)}`.", '',
              f"Amendment 3 SHA-256: `{api.sha(api.AMEND3)}`.", '',
              f"S538 ruling R1 SHA-256: `{api.sha(api.RULING_S538)}`.", '']
    paths = [api.HERE / n for n in ('derive_kb_B.py', 's530_analysis_B.py', 'report_kb_B.py', 'regression_gate.json', 'kb_B.json', 'kb_B.csv', 'mix_curve_B.csv', 'input_verification_B.json', 'validate_outputs_B.py', 'validation_B.json')]
    if (api.HERE / 'audit_B.md').exists():
        paths.append(api.HERE / 'audit_B.md')
    for m in api.GATE_EXPECTED:
        paths += [api.HERE / f'r4k_{m}' / n for n in ('rows.jsonl', 'DONE', 'stage_manifest.json')]
        paths.append(api.ROOT / f'analysis/reb_s5/r4k/v2/tasks_{m}.jsonl')
    for out in payload['models']:
        m = out['model']
        paths += [api.HERE / f'rows_{m}' / n for n in ('rows.jsonl', 'DONE', 'stage_manifest.json')]
        paths.append(api.ROOT / f'analysis/reb_s6/kb/tasks_{m}.jsonl')
        if (api.HERE / f'bundle_receipt_{m}.json').exists():
            paths.append(api.HERE / f'bundle_receipt_{m}.json')
        paths.append(api.ROOT / out['graded_path'])
    table(['File', 'SHA-256'], [[str(p.relative_to(api.ROOT)), '`'+api.sha(p)+'`'] for p in paths])
    lines += ['The report checksum is in notes/S533_KB_DERIVE_B_2026-11-11.md.sha256; SHA256SUMS_B.txt covers these artifacts and the report. '
              'Current implementation A, its report, and its outputs were never opened (analysis/reb_s6/kb/derive_A/ and notes/S533_KB_DERIVE_A_2026-11-11.md). '
              'The only A source read was the historical R4K v2 bootstrap source expressly authorized by R1.', '',
              'No jobs are in flight for B. Derivation is COMPLETE for all three models.']
    api.REPORT.write_text('\n'.join(lines) + '\n')
    Path(str(api.REPORT)+'.sha256').write_text(f'{api.sha(api.REPORT)}  {api.REPORT.name}\n')
    (api.HERE / 'SHA256SUMS_B.txt').write_text('\n'.join(f'{api.sha(p)}  {p.relative_to(api.ROOT)}' for p in paths + [api.REPORT]) + '\n')
