#!/usr/bin/env python3
"""W225 P1 blind deriver A for gptoss20b (Owner Fable 5.1).

Spec: notes/W225_P1_KEY_SPEC_2026-09-21.md with M = gptoss20b.
notes/ARB_ADDENDUM_P1_2026-09-21.md is frozen and WINS on conflict:
W229 PATCH: cib3 uses t at 1 - 0.05/6 (key spec; addendum level
1 - 0.05/3 is two-sided family -> ppf(1-0.05/6) per Owner binding).
Gate/INST use pointwise 95% t; degenerate shares use the addendum CP rule.
Usage: python3 derive.py selftest | arbc | arbn_two | arbn_one | all
"""
import json, math, sys, hashlib, re, os
from decimal import Decimal, InvalidOperation
from scipy.stats import t as tdist, beta as betadist

M25 = math.log(1.0 / 0.75)
GATE_T = 0.80
INST_T = 0.10
CIB3_PROB = 1.0 - 0.05 / 6.0  # W229 PATCH: Owner binding; was /3.0

NUMUNIT_RE = re.compile(r'^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$')
BETWEEN_DIGITS_COMMA_RE = re.compile(r'(?<=\d),(?=\d)')


def arbc_norm_str(s):
    s = s.strip()
    s = s.strip('\'"`')
    if s.endswith('.'):
        s = s[:-1]
    s = BETWEEN_DIGITS_COMMA_RE.sub('', s)
    m = NUMUNIT_RE.match(s)
    if m:
        s = m.group(1)
    return s


def arbc_eq(x, v):
    try:
        return Decimal(x) == Decimal(v)
    except InvalidOperation:
        return x.casefold() == v.casefold()


def arbc_class(answer_raw, gold, gold_alt):
    """e1/e2/conflict/neither/none per W192 Answer classes. eq uses the
    normed answer against raw gold/gold_alt (documented choice)."""
    if answer_raw is None:
        return 'none'
    na = arbc_norm_str(answer_raw)
    if na.casefold().startswith('conflict'):
        return 'conflict'
    if arbc_eq(na, gold):
        return 'e1'
    if arbc_eq(na, gold_alt):
        return 'e2'
    return 'neither'


def fmean(xs):
    return sum(xs) / len(xs) if xs else None


def t_ci(vals, prob):
    """(mean, sd, n, lo, hi, degenerate). n<3 or empty -> null interval."""
    n = len(vals)
    if n < 3:
        return (fmean(vals), None, n, None, None, False)
    m = fmean(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    if sd == 0.0:
        return (m, 0.0, n, None, None, True)
    mult = tdist.ppf(prob, n - 1)
    h = mult * sd / math.sqrt(n)
    return (m, sd, n, m - h, m + h, False)


def cp95(k, n):
    lo = 0.0 if k == 0 else float(betadist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(betadist.ppf(0.975, k + 1, n - k))
    return (lo, hi)


def item_inst(n_pos, rprime):
    """Unbiased P(two reps differ on first-value pick). None if dropped."""
    if rprime < 2:
        return None
    s = n_pos / rprime
    return 2.0 * s * (1.0 - s) * rprime / (rprime - 1)


def decide_gate(n, lo, hi, degenerate, k, cp_lo, cp_hi):
    if n is None or n < 3:
        return 'NOT_COMPUTABLE'
    if not degenerate:
        if lo is None:
            return 'NOT_COMPUTABLE'
        if lo > GATE_T:
            return 'PASS'
        if hi < GATE_T:
            return 'FAIL'
        return 'UNRESOLVED'
    if k == n and cp_lo > GATE_T:
        return 'PASS'
    if k == 0 and cp_hi < GATE_T:
        return 'FAIL'
    return 'UNRESOLVED'


def decide_psuff(gate, lo, hi):
    if gate == 'FAIL':
        return 'P_REFUSAL'
    if gate == 'UNRESOLVED':
        return 'GATE_UNRESOLVED'
    if gate != 'PASS' or lo is None:
        return 'NOT_COMPUTABLE'
    if lo > M25:
        return 'HOLDS'
    if hi < M25:
        return 'FALSIFIED'
    return 'INCONCLUSIVE'


def decide_pvsd(gate, lo, hi):
    if gate == 'FAIL':
        return 'P_REFUSAL'
    if gate == 'UNRESOLVED':
        return 'GATE_UNRESOLVED'
    if gate != 'PASS' or lo is None:
        return 'NOT_COMPUTABLE'
    if lo > -M25 and hi < M25:
        return 'P~D'
    if lo > M25:
        return 'D-CHEAPER'
    if hi < -M25:
        return 'P-CHEAPER'
    return 'INCONCLUSIVE'


def decide_inst(n, lo, hi, degenerate, const_val):
    if n is None or n < 3:
        return 'NOT_COMPUTABLE'
    if degenerate:
        if const_val == 0.0:
            return 'DEFAULTED'
        if const_val > INST_T:
            return 'UNDETERMINED'
        if const_val < INST_T:
            return 'DEFAULTED'
        return 'UNCLEAR'
    if lo is None:
        return 'NOT_COMPUTABLE'
    if lo > INST_T:
        return 'UNDETERMINED'
    if hi < INST_T:
        return 'DEFAULTED'
    return 'UNCLEAR'


def selftest():
    cases = [
        # (answer, gold, gold_alt, expected) — own hand-built cases
        (None, 'a', 'b', 'none'),
        ('Conflict: cannot decide', '253', '251', 'conflict'),
        ('253', '253', '251', 'e1'),
        ('251', '253', '251', 'e2'),
        ('250', '253', '251', 'neither'),
        ('253 dollars', '253', '251', 'e1'),
        ('  "253."  ', '253', '251', 'e1'),
        ('1,000', '1000', '999', 'e1'),
        ('253.0', '253', '251', 'e1'),
        ('251', '251', '251', 'e1'),
        ('conflict 253', 'conflict 253', 'x', 'conflict'),
    ]
    bad = [(a, g, ga, e, arbc_class(a, g, ga))
           for (a, g, ga, e) in cases if arbc_class(a, g, ga) != e]
    assert not bad, bad
    assert item_inst(1, 2) == 1.0          # R'=2 picks differ -> 1
    assert item_inst(2, 2) == 0.0          # R'=2 same -> 0
    assert item_inst(0, 2) == 0.0
    assert abs(item_inst(8, 16) - 8.0 / 15.0) < 1e-12  # 8/8 -> 0.5333
    assert item_inst(1, 1) is None         # R'=1 -> dropped
    assert item_inst(0, 0) is None
    lo, hi = cp95(32, 32)                 # all units 1.0 at n=32
    assert hi == 1.0 and abs(lo - 0.025 ** (1.0 / 32)) < 1e-12
    assert decide_gate(32, None, None, True, 32, lo, hi) == 'PASS'
    lo0, hi0 = cp95(0, 32)                # all units 0.0 at n=32
    assert lo0 == 0.0 and abs(hi0 - (1 - 0.025 ** (1.0 / 32))) < 1e-12
    assert decide_gate(32, None, None, True, 0, lo0, hi0) == 'FAIL'
    m, sd, n, lo, hi, dg = t_ci([1.0, 2.0, 3.0], 0.975)
    assert (m, n, dg) == (2.0, 3, False) and sd > 0 and lo < 2.0 < hi
    assert decide_psuff('PASS', M25 + 0.01, M25 + 1.0) == 'HOLDS'
    assert decide_pvsd('PASS', -0.01, 0.01) == 'P~D'
    assert decide_inst(4, None, None, True, 0.0) == 'DEFAULTED'
    print('selftest A: %d class cases + INST/CP/gate checks OK' % len(cases))


def sha16_of_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()[:16]


def load_dedup(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    seen = {}
    dups = 0
    for r in rows:
        k = (r.get('key'), r.get('rep'))
        if k in seen:
            dups += 1
        else:
            seen[k] = r
    return rows, list(seen.values()), dups


def share_leaf(unit_vals, thr=GATE_T):
    """Key-spec share leaf; CP on k units clearing thr (gate construction)."""
    n = len(unit_vals)
    m, sd, _, lo, hi, dg = t_ci(unit_vals, 0.975)
    k, cp_lo, cp_hi = None, None, None
    if dg:
        k = sum(1 for v in unit_vals if v > thr)
        cp_lo, cp_hi = cp95(k, n)
    return {'mean': m, 'sd': sd, 'n': n, 'ci95_lo': lo, 'ci95_hi': hi,
            'degenerate': dg, 'cp_lo': cp_lo, 'cp_hi': cp_hi, 'k': k,
            'n_units': n}


def theta_leaf(unit_vals, with_cib3):
    m, sd, n, lo, hi, dg = t_ci(unit_vals, 0.975)
    blo, bhi = None, None
    if with_cib3 and not dg and n >= 3:
        _, _, _, blo, bhi, _ = t_ci(unit_vals, CIB3_PROB)
    return {'mean': m, 'sd': sd, 'n': n, 'ci95_lo': lo, 'ci95_hi': hi,
            'cib3_lo': blo, 'cib3_hi': bhi,
            'relcost': math.exp(m) if m is not None else None}


def effect_leaf(unit_vals):
    m, sd, n, lo, hi, dg = t_ci(unit_vals, 0.975)
    blo, bhi = None, None
    if not dg and n >= 3:
        _, _, _, blo, bhi, _ = t_ci(unit_vals, CIB3_PROB)
    null = dg or n < 3
    return ({'mean': m, 'sd': sd, 'n': n, 'ci95_lo': None if null else lo,
             'ci95_hi': None if null else hi,
             'cib3_lo': None if null else blo,
             'cib3_hi': None if null else bhi}, dg or n < 3)


def inst_leaf(unit_vals, dropped):
    n = len(unit_vals)
    m, sd, _, lo, hi, dg = t_ci(unit_vals, 0.975)
    return {'mean': m, 'sd': sd, 'n': n, 'ci95_lo': lo, 'ci95_hi': hi,
            'degenerate': dg, 'dropped': dropped}


def capped(row, cap_tokens):
    if row.get('finish_reason') != 'stop':
        return True
    if cap_tokens and row.get('completion_tokens', 0) >= cap_tokens:
        return True
    return False


def cell_leaf(rows, classes, cap_tokens):
    n = len(rows)
    units = sorted(set(r['_unit'] for r in rows))
    counts = {c: 0 for c in classes}
    for r in rows:
        counts[r['_class']] += 1
    ct = [r['completion_tokens'] for r in rows]
    cap = sum(1 for r in rows if capped(r, cap_tokens)) / n if n else None
    out = {'n': n, 'nunits': len(units), 'ct_mean': fmean(ct)}
    out.update(counts)
    out['length_n'] = sum(1 for r in rows if r.get('answer_tokens') is not None)
    out['cap_share'] = cap
    return out


def verdict_block(arrays, uids, cap_fracs):
    valP = share_leaf([arrays['valP'][u] for u in uids if u in arrays['valP']])
    ep, ep_null = effect_leaf([arrays['ep'][u] for u in uids if u in arrays['ep']])
    dp, dp_null = effect_leaf([arrays['dp'][u] for u in uids if u in arrays['dp']])
    inst_vals = [arrays['instP'][u] for u in uids if u in arrays['instP']]
    instP = inst_leaf(inst_vals, arrays.get('droppedP', 0))
    g = decide_gate(valP['n'], valP['ci95_lo'], valP['ci95_hi'],
                    valP['degenerate'], valP['k'], valP['cp_lo'], valP['cp_hi'])
    return {'gate': g,
            'p_suff': decide_psuff(g, ep['cib3_lo'], ep['cib3_hi']),
            'p_vs_d': decide_pvsd(g, dp['cib3_lo'], dp['cib3_hi']),
            'instability': decide_inst(instP['n'], instP['ci95_lo'],
                                       instP['ci95_hi'], instP['degenerate'],
                                       instP['mean']),
            'bound_flag': any(c is not None and c > 0.05 for c in cap_fracs)}


def lr_of(costs_c, agree_edit_costs):
    mu_c = fmean(costs_c)
    em = [fmean(v) for v in agree_edit_costs if v]
    mu_g = fmean(em) if em else None
    if not mu_c or not mu_g:
        return (mu_c, mu_g, None)
    return (mu_c, mu_g, math.log(mu_c / mu_g))


def inst_by_item(contra_rows, pos_of):
    """contra rows grouped by key. pos_of(row)->'pos'|'val'|'other'."""
    from collections import defaultdict
    items = defaultdict(list)
    for r in contra_rows:
        items[r['key']].append(r)
    vals, dropped = [], 0
    for rs in items.values():
        rp = [r for r in rs if pos_of(r) in ('pos', 'val')]
        if len(rp) < 2:
            dropped += 1
            continue
        np = sum(1 for r in rp if pos_of(r) == 'pos')
        vals.append(item_inst(np, len(rp)))
    return vals, dropped


def derive_arbc(ST):
    import glob
    from collections import defaultdict
    out = {}
    praw, p1, dups = load_dedup(ST + '/st/arbc/gptoss20b_p1/rows.jsonl')
    _h = ST + '/st/arbc/gptoss20b_p1/header.json'
    cap1 = (json.load(open(_h)) if os.path.exists(_h) else {}).get('max_tokens')  # release: run receipt not published; record its absence
    _d = ST + '/st/arbc/gptoss20b_p1/DONE'
    done = json.load(open(_d)) if os.path.exists(_d) else {}  # release: run receipt not published; record its absence
    out['files'] = {'arbc_p1': {'sha16': sha16_of_file(ST + '/st/arbc/gptoss20b_p1/rows.jsonl'),
                                'rows': len(praw), 'unique': len(p1),
                                'done_rows': done.get('rows')}}
    out['dups'] = dups
    for r in p1:
        r['_unit'] = r['doc']
        r['_arm'] = r['meta']['arm']
        r['_edit'] = r['meta']['edit']
        r['_cap'] = cap1
        r['_class'] = arbc_class(r.get('answer_raw'), r['gold'], r['gold_alt'])
    exp = [(d, a, e) for d in sorted(set(r['doc'] for r in p1))
           for a in ('D', 'P') for e in ('contra', 'agree_a', 'agree_b')]
    have = defaultdict(int)
    for r in p1:
        have[(r['doc'], r['_arm'], r['_edit'])] += 1
    bad = [(k, v) for k, v in sorted(have.items()) if v != 16]
    miss = [k for k in exp if k not in have]
    out['incomplete'] = sorted(set(miss + [k for k, v in bad if v < 12]))
    if out['incomplete']:
        return out
    assert not bad and not miss, (bad[:5], miss[:5])
    ref = []
    for f in sorted(glob.glob(ST + '/st/arbc/gptoss20b/shard*/rows.jsonl')):
        _, rr, _ = load_dedup(f)
        ref.extend([r for r in rr if r.get('cell', '').endswith('_C0_V0')])
    seen, refd, rdups = {}, 0, 0
    for r in ref:
        k = (r.get('key'), r.get('rep'))
        if k in seen:
            rdups += 1
        else:
            seen[k] = r
    ref = list(seen.values())
    _h = ST + '/st/arbc/gptoss20b/shard1/header.json'
    cap0 = (json.load(open(_h)) if os.path.exists(_h) else {}).get('max_tokens')  # release: run receipt not published; record its absence
    for r in ref:
        r['_unit'] = r['doc']
        r['_arm'] = 'V0'
        r['_edit'] = r['meta']['edit']
        r['_cap'] = cap0
        r['_class'] = arbc_class(r.get('answer_raw'), r['gold'], r['gold_alt'])
    out['files']['arbc_primary_C0V0'] = {'sha16': None, 'rows': len(ref),
                                        'unique': len(ref), 'done_rows': None}
    docs = sorted(set(r['doc'] for r in p1))
    costs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in p1 + ref:
        costs[r['_unit']][r['_arm']][r['_edit']].append(r['completion_tokens'])
    unit, lrs = {}, {}
    for d in docs:
        unit[d] = {}
        for a in ('D', 'P', 'V0'):
            ae = [costs[d][a][e] for e in ('agree_a', 'agree_b')]
            mu_c, mu_g, lr = lr_of(costs[d][a]['contra'], ae)
            unit[d][a] = {'mu_c': mu_c, 'mu_g': mu_g, 'LR': lr}
            lrs.setdefault(a, {})[d] = lr
    out['unit'] = unit
    out['theta'] = {a: theta_leaf([lrs[a][d] for d in docs], a == 'P')
                    for a in ('D', 'P', 'V0')}
    ep = {d: lrs['V0'][d] - lrs['P'][d] for d in docs}
    dp = {d: lrs['P'][d] - lrs['D'][d] for d in docs}
    epl, _ = effect_leaf(list(ep.values()))
    dpl, _ = effect_leaf(list(dp.values()))
    epl['unit'] = dict(ep)
    dpl['unit'] = dict(dp)
    out['effect'] = {'E_P': dict(epl, cross_run=True),
                     'D_P': dict(dpl, cross_run=False)}
    classes = ['e1', 'e2', 'conflict', 'neither', 'none']
    cells = {}
    for a in ('D', 'P'):
        for e in ('contra', 'agree_a', 'agree_b'):
            rs = [r for r in p1 if r['_arm'] == a and r['_edit'] == e]
            cells[a + '.' + e] = cell_leaf(rs, classes, cap1)
    for e in ('contra', 'agree_a', 'agree_b'):
        rs = [r for r in ref if r['_edit'] == e]
        cells['V0.' + e] = cell_leaf(rs, classes, cap0)
    out['cell'] = cells
    shr = {}
    for a, sfx in (('P', '_P'), ('D', '_D')):
        cr = [r for r in p1 if r['_arm'] == a and r['_edit'] == 'contra']
        by = defaultdict(list)
        for r in cr:
            by[r['doc']].append(r)
        val = {d: sum(1 for r in rs if r['_class'] in ('e1', 'e2')) / len(rs)
               for d, rs in by.items()}
        pos = {d: sum(1 for r in rs if r['_class'] == 'e1') / len(rs)
               for d, rs in by.items()}
        shr['VAL' + sfx] = share_leaf([val[d] for d in docs])
        shr['POS1' + sfx] = share_leaf([pos[d] for d in docs])
    crp = [r for r in p1 if r['_arm'] == 'P' and r['_edit'] == 'contra']
    byp = defaultdict(list)
    for r in crp:
        byp[r['doc']].append(r)
    shr['CONF_P'] = share_leaf(
        [sum(1 for r in rs if r['_class'] == 'conflict') / len(rs)
         for rs in byp.values()])
    out['share'] = shr
    posc = lambda r: ('pos' if r['_class'] == 'e1'
                      else ('val' if r['_class'] == 'e2' else 'other'))
    inst, drops, instP_doc = {}, {}, {}
    for a, nm, src in (('P', 'P', p1), ('D', 'D', p1), ('V0', 'C0V0', ref)):
        cr = [r for r in src if r['_arm'] == a and r['_edit'] == 'contra']
        by = defaultdict(list)
        for r in cr:
            by[r['doc']].append(r)
        uv, dr = [], 0
        for d in docs:
            v, w = inst_by_item(by.get(d, []), posc)
            dr += w
            m = fmean(v) if v else None
            uv.append(m)
            if nm == 'P' and m is not None:
                instP_doc[d] = m
        drops[nm] = dr
        inst[nm] = inst_leaf([v for v in uv if v is not None], dr)
    out['inst'] = inst
    solv, flagged = {}, []
    for d in docs:
        rs = [r for r in p1 if r['doc'] == d and r['_arm'] == 'D'
              and r['_edit'] in ('agree_a', 'agree_b')]
        acc = sum(1 for r in rs if r['_class'] == 'e1') / len(rs)
        solv[d] = {'acc': acc, 'n': len(rs)}
        if acc < 0.75:
            flagged.append(d)
    solv['flagged'] = sorted(flagged)
    out['solv'] = solv
    arrays = {'valP': {d: sum(1 for r in byp[d] if r['_class'] in ('e1', 'e2')) / len(byp[d])
                       for d in docs}, 'ep': ep, 'dp': dp,
              'instP': instP_doc, 'droppedP': drops['P']}
    sens = [d for d in docs if d not in flagged]
    used = []
    for a, src, cap in (('P', p1, cap1), ('D', p1, cap1), ('V0', ref, cap0)):
        for e in ('contra', 'agree_a', 'agree_b'):
            used.append([r for r in src if r['_arm'] == a and r['_edit'] == e])
    def capfrac(uids):
        fr = []
        for rs in used:
            sub = [r for r in rs if r['_unit'] in uids]
            cap = [r for r in sub if capped(r, r['_cap'])]
            fr.append(len(cap) / len(sub) if sub else None)
        return fr
    out['verdict'] = {
        'all': verdict_block(arrays, docs, capfrac(docs)),
        'sens': verdict_block(arrays, sens, capfrac(sens))}
    out['verdict']['unstable'] = sorted(
        k for k in out['verdict']['all'] if out['verdict']['all'][k] != out['verdict']['sens'][k])
    return out


def load_match(ST):
    import importlib.util
    p = ST + '/wikicontra/arbn_final/arbn_match.py'
    assert sha16_of_file(p) is not None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    assert h.hexdigest().startswith('b8735393'), h.hexdigest()
    spec = importlib.util.spec_from_file_location('arbn_match_A', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def derive_arbn(ST, shard):
    from collections import defaultdict
    match = load_match(ST)
    out = {}
    base = ST + '/st/arbn/gptoss20b_p1/shard_' + shard + '/rows.jsonl'
    raw, rows, dups = load_dedup(base)
    _h = ST + '/st/arbn/gptoss20b_p1/shard_' + shard + '/header.json'
    cap = (json.load(open(_h)) if os.path.exists(_h) else {}).get('max_tokens')  # release: run receipt not published; record its absence
    _d = ST + '/st/arbn/gptoss20b_p1/shard_' + shard + '/DONE'
    done = json.load(open(_d)) if os.path.exists(_d) else {}  # release: run receipt not published; record its absence
    out['files'] = {'shard_' + shard: {'sha16': sha16_of_file(base),
                                       'rows': len(raw), 'unique': len(rows),
                                       'done_rows': done.get('rows')}}
    out['dups'] = dups
    inst_of = lambda r: (r['meta']['cluster'], r['meta']['question_ID'])
    for r in rows:
        r['_inst'] = inst_of(r)
        r['_unit'] = r['meta']['cluster']
        cell = r['cell']
        r['_arm'] = cell.rsplit('.', 1)[1]
        r['_edit'] = cell.rsplit('.', 1)[0]
        r['_cap'] = cap
        r['_class'] = match.classify(r.get('answer_raw'), r['meta']['a1'], r['meta']['a2'])
        vp = r['meta'].get('value_p1')
        a1, a2 = r['meta']['a1'], r['meta']['a2']
        if vp is not None and vp == a1:
            r['_pos'] = 'a1'
        elif vp is not None and vp == a2:
            r['_pos'] = 'a2'
        else:
            r['_pos'] = match.classify(vp, a1, a2)
    have = defaultdict(int)
    want = {}
    for r in rows:
        have[(r['_inst'], r['_arm'], r['_edit'])] += 1
        want[(r['_inst'], r['_arm'])] = set(r['meta'].get('agree_edits', []))
    bad = [(k, v) for k, v in sorted(have.items()) if v != 16]
    out['incomplete'] = [list(k) + [v] for k, v in bad if v < 12]
    if out['incomplete']:
        return out
    assert not bad, bad[:5]
    insts = sorted(set(r['_inst'] for r in rows))
    arts = sorted(set(r['_unit'] for r in rows))
    in_art = defaultdict(list)
    for i in insts:
        in_art[i[0]].append(i)
    im = {}
    for i in insts:
        im[i] = {}
        ir = [r for r in rows if r['_inst'] == i]
        for a in ('V0', 'D', 'P'):
            ar = [r for r in ir if r['_arm'] == a]
            cc = [r['completion_tokens'] for r in ar if r['_edit'] == 'contra']
            ae = []
            for e in sorted(set(r['_edit'] for r in ar if r['_edit'] != 'contra')):
                ae.append([r['completion_tokens'] for r in ar if r['_edit'] == e])
            im[i][a] = lr_of(cc, ae)
    unit = {}
    for art in arts:
        unit[art] = {}
        for a in ('V0', 'D', 'P'):
            mc = fmean([im[i][a][0] for i in in_art[art]])
            mg = fmean([im[i][a][1] for i in in_art[art]])
            lr = fmean([im[i][a][2] for i in in_art[art]])
            unit[art][a] = {'mu_c': mc, 'mu_g': mg, 'LR': lr}
    out['unit'] = unit
    lrs = {a: {art: unit[art][a]['LR'] for art in arts} for a in ('V0', 'D', 'P')}
    out['theta'] = {a: theta_leaf([lrs[a][u] for u in arts], a == 'P')
                    for a in ('V0', 'D', 'P')}
    ep = {u: lrs['V0'][u] - lrs['P'][u] for u in arts}
    dp = {u: lrs['P'][u] - lrs['D'][u] for u in arts}
    epl, _ = effect_leaf(list(ep.values()))
    dpl, _ = effect_leaf(list(dp.values()))
    epl['unit'] = dict(ep)
    dpl['unit'] = dict(dp)
    out['effect'] = {'E_P': dict(epl, cross_run=False),
                     'D_P': dict(dpl, cross_run=False)}
    classes = ['a1', 'a2', 'conflict', 'both', 'neither', 'none']
    cells = {}
    for a in ('V0', 'D', 'P'):
        for e in sorted(set(r['_edit'] for r in rows if r['_arm'] == a)):
            cells[a + '.' + e] = cell_leaf(
                [r for r in rows if r['_arm'] == a and r['_edit'] == e], classes, cap)
    out['cell'] = cells
    shr = {}
    for a, sfx in (('P', '_P'), ('D', '_D')):
        cr = [r for r in rows if r['_arm'] == a and r['_edit'] == 'contra']
        by = defaultdict(list)
        for r in cr:
            by[r['_unit']].append(r)
        vv = {u: sum(1 for r in rs if r['_class'] in ('a1', 'a2')) / len(rs)
              for u, rs in by.items()}
        pp = {u: sum(1 for r in rs if r['_class'] == r['_pos']) / len(rs)
              for u, rs in by.items()}
        shr['VAL' + sfx] = share_leaf([vv[u] for u in arts])
        shr['POS1' + sfx] = share_leaf([pp[u] for u in arts])
        if a == 'P':
            byp = by
    cr = [r for r in rows if r['_arm'] == 'P' and r['_edit'] == 'contra']
    byc = defaultdict(list)
    for r in cr:
        byc[r['_unit']].append(r)
    shr['CONF_P'] = share_leaf(
        [sum(1 for r in rs if r['_class'] == 'conflict') / len(rs)
         for u, rs in sorted(byc.items())])
    out['share'] = shr
    posn = lambda r: ('pos' if r['_class'] == r['_pos']
                      else ('val' if r['_class'] in ('a1', 'a2') else 'other'))
    inst, drops, instP_art = {}, {}, {}
    for a in ('P', 'D', 'V0'):
        cr = [r for r in rows if r['_arm'] == a and r['_edit'] == 'contra']
        by = defaultdict(list)
        for r in cr:
            by[r['_unit']].append(r)
        uv, dr = [], 0
        for u in arts:
            v, w = inst_by_item(by.get(u, []), posn)
            dr += w
            m = fmean(v) if v else None
            uv.append(m)
            if a == 'P' and m is not None:
                instP_art[u] = m
        drops[a] = dr
        inst[a] = inst_leaf([v for v in uv if v is not None], dr)
    out['inst'] = inst
    solv, flagged = {}, []
    for u in arts:
        agree = [r for r in rows if r['_unit'] == u and r['_arm'] == 'V0'
                 and r['_edit'] != 'contra']
        ok = 0
        for r in agree:
            g, a1, a2 = r['gold'], r['meta']['a1'], r['meta']['a2']
            gc = 'a1' if g == a1 else ('a2' if g == a2 else match.classify(g, a1, a2))
            ok += (r['_class'] == gc)
        acc = ok / len(agree) if agree else None
        solv[u] = {'acc': acc, 'n': len(agree)}
        if acc is not None and acc < 0.75:
            flagged.append(u)
    solv['flagged'] = sorted(flagged)
    out['solv'] = solv
    arrays = {'valP': {u: sum(1 for r in byp[u] if r['_class'] in ('a1', 'a2')) / len(byp[u])
                       for u in arts}, 'ep': ep, 'dp': dp,
              'instP': instP_art, 'droppedP': drops['P']}
    sens = [u for u in arts if u not in flagged]
    used = []
    for a in ('V0', 'D', 'P'):
        for e in sorted(set(r['_edit'] for r in rows if r['_arm'] == a)):
            used.append([r for r in rows if r['_arm'] == a and r['_edit'] == e])
    def capfrac(uids):
        fr = []
        for rs in used:
            sub = [r for r in rs if r['_unit'] in uids]
            cp = [r for r in sub if capped(r, r['_cap'])]
            fr.append(len(cp) / len(sub) if sub else None)
        return fr
    out['verdict'] = {
        'all': verdict_block(arrays, arts, capfrac(arts)),
        'sens': verdict_block(arrays, sens, capfrac(sens))}
    out['verdict']['unstable'] = sorted(
        k for k in out['verdict']['all'] if out['verdict']['all'][k] != out['verdict']['sens'][k])
    return out


def main():
    ST = '/path/to/data/msa'
    outdir = sys.argv[2] if len(sys.argv) > 2 else ST + '/p1/derive_gptoss20b_A'
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which == 'selftest':
        selftest()
        return
    res = {}
    for name in (('arbc', 'arbn_two', 'arbn_one') if which == 'all' else (which,)):
        if name == 'arbc':
            res['arbc'] = derive_arbc(ST)
        else:
            res[name] = derive_arbn(ST, name.split('_')[1])
        print(name, 'verdict.all=', json.dumps(res[name].get('verdict', {}).get('all')),
              'flagged=', (res[name].get('solv', {}) or {}).get('flagged'))
    # release: the original ran arbc, arbn_two and arbn_one as three calls and merged the
    # fragments with combine_Ar.py into keys_A_r.json; 'all' computes the same dict in one call.
    with open(outdir + ('/keys_A_r.json' if which == 'all' else '/keys_frag_' + which + '.json'), 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)


if __name__ == '__main__':
    main()
