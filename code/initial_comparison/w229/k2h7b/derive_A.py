#!/usr/bin/env python3
"""W225 P1 blind deriver A for k2h7b (Owner Fable 5.1).
Spec: notes/W225_P1_KEY_SPEC_2026-09-21.md; addendum
notes/ARB_ADDENDUM_P1_2026-09-21.md wins on conflict (none found;
cib3 quantile = t.ppf(1-0.05/6,df) per OWNER NOTE).
Corpora: arbc, arbn_two, arbn_one. M=k2h7b.
"""
import json, hashlib, re, math, sys
from decimal import Decimal, InvalidOperation
from collections import Counter, defaultdict

M25 = math.log(1/0.75)
Q95 = 0.975
QB3 = 1 - 0.05/6  # two-sided simultaneous family of three
GATE_T = 0.80
SENS_T = 0.75

_NUM_SUFFIX = re.compile(r'^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$')
_COMMA_DIG = re.compile(r'(?<=\d),(?=\d)')

def arbc_strip(s):
    t = s.strip()
    if len(t) >= 2 and ((t[0] == t[-1] == '"') or (t[0] == t[-1] == "'") or (t[0] == t[-1] == '`')):
        t = t[1:-1].strip()
    else:
        if t[:1] in ('"', "'", '`'):
            t = t[1:].strip() if False else t
        # only surrounding pair stripped above; lone quote kept
    if t.endswith('.'):
        t = t[:-1]
    t = _COMMA_DIG.sub('', t)
    m = _NUM_SUFFIX.match(t)
    if m:
        t = m.group(1)
    return t

def _dec(s):
    try:
        return Decimal(s)
    except (InvalidOperation, ValueError, AttributeError):
        return None

def arbc_eq(x, v):
    if x is None or v is None:
        return False
    dx, dv = _dec(str(x).strip()), _dec(str(v).strip())
    if dx is not None and dv is not None:
        return dx == dv
    return str(x).casefold() == str(v).casefold()

def arbc_norm(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return 'none'
    s = str(answer_raw)
    n = arbc_strip(s)
    if n.casefold().startswith('conflict'):
        return 'conflict'
    if arbc_eq(n, gold):
        return 'e1'
    if arbc_eq(n, gold_alt):
        return 'e2'
    return 'neither'

def arbc_selftest():
    cases = [
        (None, '253', '251', 'none'),
        ('conflict: both say X', '253', '251', 'conflict'),
        ('  "253." ', '253', '251', 'e1'),
        ('251', '253', '251', 'e2'),
        ('999', '253', '251', 'neither'),
        ('253 people', '253', '251', 'e1'),
        ('2,531 residents', '2531', '251', 'e1'),
        ('253.0', '253', '251', 'e1'),
        ('CONFLICT', '253', '251', 'conflict'),
        ('251.', '253', '251', 'e2'),
    ]
    bad = [(a, e, arbc_norm(a, g, ga)) for a, g, ga, e in cases if arbc_norm(a, g, ga) != e]
    assert not bad, bad
    return True

def arbn_first_class(value_p1, a1, a2, classify):
    if value_p1 is not None:
        if str(value_p1) == str(a1):
            return 'a1'
        if str(value_p1) == str(a2):
            return 'a2'
    return classify(value_p1 if value_p1 is not None else '___none___', a1, a2)

def sha16(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]

def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    seen = {}
    dups = 0
    for r in rows:
        k = (str(r.get('key')), str(r.get('rep')))
        if k in seen:
            dups += 1
        else:
            seen[k] = r
    return rows, list(seen.values()), dups

def done_val(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}

def mean_sd(xs):
    n = len(xs)
    if n == 0:
        return None, None, 0
    m = sum(xs) / n
    if n < 2:
        return m, 0.0, n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(max(v, 0.0)), n

def t_ci(xs, q):
    from scipy.stats import t as tdist
    n = len(xs)
    if n < 3:
        return None, None
    m, sd, _ = mean_sd(xs)
    if sd == 0.0:
        return None, None
    w = tdist.ppf(q, n - 1) * sd / math.sqrt(n)
    return m - w, m + w

def cp_interval(k, n):
    from scipy.stats import beta as bdist
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(bdist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(bdist.ppf(0.975, k + 1, n - k))
    return lo, hi

def inst_item_value(first_flags):
    rp = len(first_flags)
    if rp < 2:
        return None
    s = sum(1 for x in first_flags if x) / rp
    return 2 * s * (1 - s) * rp / (rp - 1)

def stats_selftest():
    assert inst_item_value([True, False]) == 1.0
    assert inst_item_value([True, True]) == 0.0
    v = inst_item_value([True] * 8 + [False] * 8)
    assert abs(v - 8 / 15) < 1e-12, v
    assert inst_item_value([True]) is None
    lo, hi = t_ci([0.5, 0.6, 0.7], Q95)
    assert lo is not None and lo < 0.6 < hi
    assert t_ci([1.0, 1.0, 1.0], Q95) == (None, None)
    assert t_ci([1.0, 2.0], Q95) == (None, None)
    n = 32
    assert 0.025 ** (1 / n) > 0.80  # all-1.0 at n=32 -> PASS
    assert (1 - 0.025 ** (1 / n)) < 0.80  # k=0 bound below .80
    return True

def arbc_parse(row):
    cell = str(row.get('cell'))
    doc = str(row.get('doc') or row.get('meta', {}).get('doc'))
    arm = str(row.get('meta', {}).get('arm') or cell.split('_')[-1])
    if '_contra_' in cell:
        edit = 'contra'
    elif '_agree_a_' in cell:
        edit = 'agree_a'
    elif '_agree_b_' in cell:
        edit = 'agree_b'
    else:
        edit = str(row.get('meta', {}).get('edit'))
    return doc, arm, edit

def unit_lr(ct_contra, ct_agrees):
    # ct_agrees: list of per-edit mean costs
    if not ct_contra or not ct_agrees or any(g is None for g in ct_agrees):
        return None
    import statistics
    mc = sum(ct_contra) / len(ct_contra)
    mg = sum(sum(g) / len(g) for g in ct_agrees) / len(ct_agrees)
    if mc <= 0 or mg <= 0:
        return None
    mu_c = mc
    return mu_c, mg, math.log(mc / mg)

def summ(xs, q2=None):
    m, sd, n = mean_sd(xs)
    if m is None:
        return {'mean': None, 'sd': None, 'n': 0, 'ci95_lo': None,
                'ci95_hi': None, 'cib3_lo': None, 'cib3_hi': None}
    lo, hi = t_ci(xs, Q95)
    o = {'mean': m, 'sd': sd, 'n': n, 'ci95_lo': lo, 'ci95_hi': hi,
         'cib3_lo': None, 'cib3_hi': None}
    if q2:
        lo3, hi3 = t_ci(xs, QB3)
        o['cib3_lo'], o['cib3_hi'] = lo3, hi3
    return o

def gate_from_share(unit_shares):
    # returns (gate, degenerate, cp_lo, cp_hi, k, n)
    if isinstance(unit_shares, dict):
        unit_shares = list(unit_shares.values())
    n = len(unit_shares)
    if n < 3:
        return 'NOT_COMPUTABLE', False, None, None, None, n
    m, sd, _ = mean_sd(unit_shares)
    if sd == 0.0:
        k = sum(1 for x in unit_shares if x > GATE_T)
        if k == n and (0.025 ** (1 / n)) > GATE_T:
            return 'PASS', True, 0.025 ** (1 / n), 1.0, k, n
        if k == 0 and (1 - 0.025 ** (1 / n)) < GATE_T:
            return 'FAIL', True, 0.0, 1 - 0.025 ** (1 / n), k, n
        lo, hi = cp_interval(k, n)
        return 'UNRESOLVED', True, lo, hi, k, n
    lo, hi = t_ci(unit_shares, Q95)
    if lo is None:
        return 'NOT_COMPUTABLE', False, None, None, None, n
    if lo > GATE_T:
        return 'PASS', False, None, None, None, n
    if hi < GATE_T:
        return 'FAIL', False, None, None, None, n
    return 'UNRESOLVED', False, None, None, None, n

def decide(gate, e_vals, d_vals, inst_vals):
    es = summ(e_vals, True)
    ds = summ(d_vals, True)
    ins = summ(inst_vals)
    elo, ehi = es['cib3_lo'], es['cib3_hi']
    dlo, dhi = ds['cib3_lo'], ds['cib3_hi']
    if gate == 'NOT_COMPUTABLE':
        ps, vd = 'NOT_COMPUTABLE', 'NOT_COMPUTABLE'
    elif gate == 'FAIL':
        ps, vd = 'P_REFUSAL', 'P_REFUSAL'
    elif gate != 'PASS':
        ps, vd = 'GATE_UNRESOLVED', 'GATE_UNRESOLVED'
    else:
        if elo is None or ehi is None:
            ps = 'NOT_COMPUTABLE'
        elif elo > M25:
            ps = 'HOLDS'
        elif ehi < M25:
            ps = 'FALSIFIED'
        else:
            ps = 'INCONCLUSIVE'
        if dlo is None or dhi is None:
            vd = 'NOT_COMPUTABLE'
        elif dlo > -M25 and dhi < M25:
            vd = 'P~D'
        elif dlo > M25:
            vd = 'D-CHEAPER'
        elif dhi < -M25:
            vd = 'P-CHEAPER'
        else:
            vd = 'INCONCLUSIVE'
    # instability on 95% t of INST_P; all-zero degenerate -> DEFAULTED
    n = len(inst_vals)
    if n < 3:
        il = 'NOT_COMPUTABLE'
    else:
        m, sd, _ = mean_sd(inst_vals)
        if sd == 0.0:
            il = 'DEFAULTED' if m == 0.0 else 'NOT_COMPUTABLE'
        else:
            lo, hi = t_ci(inst_vals, Q95)
            if lo is None:
                il = 'NOT_COMPUTABLE'
            elif lo > 0.10:
                il = 'UNDETERMINED'
            elif hi < 0.10:
                il = 'DEFAULTED'
            else:
                il = 'UNCLEAR'
    return {'p_suff': ps, 'p_vs_d': vd, 'instability': il,
            'e': es, 'd': ds, 'inst': ins}

def inst_by_unit(contra_rows_by_item):
    # {unit: {item: [bool is_first among value reps]}}
    out = {}
    dropped = 0
    for unit, items in contra_rows_by_item.items():
        vals = []
        for item, flags in items.items():
            v = inst_item_value(flags)
            if v is None:
                dropped += 1
            else:
                vals.append(v)
        out[unit] = vals
    return out, dropped

def share_summ(unit_shares):
    # unit_shares: {unit: share}
    xs = [v for v in unit_shares.values() if v is not None]
    s = summ(xs)
    m, sd, n = mean_sd(xs) if xs else (None, None, 0)
    deg = (n >= 1 and sd == 0.0)
    if deg and n >= 3:
        k = sum(1 for x in xs if x > GATE_T)
        lo, hi = (0.025 ** (1 / n), 1.0) if k == n else ((0.0, 1 - 0.025 ** (1 / n)) if k == 0 else cp_interval(k, n))
        return {**s, 'degenerate': True, 'cp_lo': lo, 'cp_hi': hi, 'k': k, 'n_units': n}
    return {**s, 'degenerate': bool(deg), 'cp_lo': None, 'cp_hi': None,
            'k': None, 'n_units': n}

def inst_summ(unit_vals, dropped):
    xs = [sum(v) / len(v) for v in unit_vals.values() if v]
    s = summ(xs)
    m, sd, n = mean_sd(xs) if xs else (None, None, 0)
    return {**s, 'degenerate': bool(n >= 1 and sd == 0.0),
            'dropped': dropped}

def derive_arbc(p1_path, pref_paths, done_p1):
    _, p1, dups = load_rows(p1_path)
    files = {'p1': {'sha16': sha16(p1_path), 'rows': sum(1 for _ in open(p1_path)),
                    'unique': len(p1), 'done_rows': done_p1.get('rows')}}
    groups = defaultdict(list)
    for r in p1:
        doc, arm, edit = arbc_parse(r)
        groups[(doc, arm, edit)].append(r)
    docs = sorted({d for d, _, _ in groups})
    incomplete = []
    for d in docs:
        for arm in ('D', 'P'):
            for edit in ('contra', 'agree_a', 'agree_b'):
                if len(groups.get((d, arm, edit), [])) < 12:
                    incomplete.append(d + '.' + arm + '.' + edit)
    # primary C0V0
    pref = []
    for p in pref_paths:
        _, u, _ = load_rows(p)
        pref.extend(u)
    ref = [r for r in pref if str(r.get('cell', '')).endswith('_C0_V0')]
    rg = defaultdict(list)
    for r in ref:
        m = r.get('meta', {}) if isinstance(r.get('meta'), dict) else {}
        edit = m.get('edit') or ('contra' if '_contra_' in str(r.get('cell')) else 'agree')
        doc = str(r.get('doc') or m.get('doc'))
        rg[(doc, str(edit))].append(r)
    for d in sorted({d for d, _ in rg}):
        for edit in ('contra', 'agree_a', 'agree_b'):
            if len(rg.get((d, edit), [])) < 12:
                incomplete.append('ref.' + d + '.' + edit)
    return files, dups, incomplete, groups, rg

def cell_leaf(rows):
    n = len(rows)
    units = sorted({str(r.get('doc') or (r.get('meta') or {}).get('doc')) for r in rows})
    ct = [int(r.get('completion_tokens', 0)) for r in rows]
    cc = Counter(arbc_norm(r.get('answer_raw'), r.get('gold'), r.get('gold_alt')) for r in rows)
    cap = sum(1 for r in rows if str(r.get('finish_reason')) == 'length')
    return {'n': n, 'nunits': len(units),
            'ct_mean': (sum(ct) / n) if n else None,
            'e1': cc.get('e1', 0), 'e2': cc.get('e2', 0),
            'conflict': cc.get('conflict', 0), 'neither': cc.get('neither', 0),
            'none': cc.get('none', 0),
            'length_n': sum(1 for r in rows if r.get('answer_raw') is not None),
            'cap_share': (cap / n) if n else None}

def arbc_units(groups, rg):
    docs = sorted({d for d, _, _ in groups} | {d for d, _ in rg})
    unit, shares, items = {}, {}, {}
    solv = {}
    for d in docs:
        lr = {}
        for arm in ('P', 'D'):
            cc = [int(r.get('completion_tokens', 0)) for r in groups.get((d, arm, 'contra'), [])]
            aa = [int(r.get('completion_tokens', 0)) for r in groups.get((d, arm, 'agree_a'), [])]
            ab = [int(r.get('completion_tokens', 0)) for r in groups.get((d, arm, 'agree_b'), [])]
            t = unit_lr(cc, [aa, ab]) if aa and ab else None
            lr[arm] = t
        rc = [int(r.get('completion_tokens', 0)) for r in rg.get((d, 'contra'), [])]
        ra = [int(r.get('completion_tokens', 0)) for r in rg.get((d, 'agree_a'), [])]
        rb = [int(r.get('completion_tokens', 0)) for r in rg.get((d, 'agree_b'), [])]
        lr['C0V0'] = unit_lr(rc, [ra, rb]) if ra and rb else None
        unit[d] = lr
        sh = {}
        for arm in ('P', 'D'):
            rows = groups.get((d, arm, 'contra'), [])
            n = len(rows)
            if n:
                cl = [arbc_norm(r.get('answer_raw'), r.get('gold'), r.get('gold_alt')) for r in rows]
                sh[arm] = {'VAL': sum(1 for c in cl if c in ('e1', 'e2')) / n,
                           'CONF': sum(1 for c in cl if c == 'conflict') / n,
                           'POS1': sum(1 for c in cl if c == 'e1') / n}
        shares[d] = sh
        it = {}
        for arm, src in (('P', groups), ('D', groups)):
            per = defaultdict(list)
            for r in src.get((d, arm, 'contra'), []):
                per.setdefault(str(r.get('key')), [])
            for r in src.get((d, arm, 'contra'), []):
                c = arbc_norm(r.get('answer_raw'), r.get('gold'), r.get('gold_alt'))
                if c in ('e1', 'e2'):
                    per[str(r.get('key'))].append(c == 'e1')
            it[arm] = per
        per0 = defaultdict(list)
        for r in rg.get((d, 'contra'), []):
            per0.setdefault(str(r.get('key')), [])
        for r in rg.get((d, 'contra'), []):
            c = arbc_norm(r.get('answer_raw'), r.get('gold'), r.get('gold_alt'))
            if c in ('e1', 'e2'):
                per0[str(r.get('key'))].append(c == 'e1')
        it['C0V0'] = per0
        items[d] = it
        dag = groups.get((d, 'D', 'agree_a'), []) + groups.get((d, 'D', 'agree_b'), [])
        if dag:
            cl = [arbc_norm(r.get('answer_raw'), r.get('gold'), r.get('gold_alt')) for r in dag]
            solv[d] = {'acc': sum(1 for c in cl if c == 'e1') / len(cl), 'n': len(cl)}
        else:
            solv[d] = {'acc': None, 'n': 0}
    return docs, unit, shares, items, solv

def arbc_set(docs, unit, shares, items, solv, keep):
    dd = [d for d in docs if d in keep]
    th = {}
    for arm in ('P', 'D', 'C0V0'):
        xs = [(d, unit[d][arm][2]) for d in dd if unit.get(d, {}).get(arm)]
        s = summ([v for _, v in xs], arm == 'P')
        s['relcost'] = math.exp(s['mean']) if s['mean'] is not None else None
        if arm != 'P':
            s['cib3_lo'], s['cib3_hi'] = None, None
        th[arm] = {**s, 'units': [d for d, _ in xs]}
        th[arm + '_leaf'] = {d: ({'mu_c': unit[d][arm][0], 'mu_g': unit[d][arm][1],
                                  'LR': unit[d][arm][2]}) for d, _ in xs}
    e_vals, e_units, d_vals, d_units = [], [], [], []
    for d in dd:
        a = unit.get(d, {})
        if a.get('C0V0') and a.get('P'):
            e_vals.append(a['C0V0'][2] - a['P'][2])
            e_units.append(d)
        if a.get('P') and a.get('D'):
            d_vals.append(a['P'][2] - a['D'][2])
            d_units.append(d)
    sh = {}
    for name, arm, key in (('VAL_P', 'P', 'VAL'), ('CONF_P', 'P', 'CONF'),
                           ('POS1_P', 'P', 'POS1'), ('VAL_D', 'D', 'VAL'),
                           ('POS1_D', 'D', 'POS1')):
        us = {d: shares[d][arm][key] for d in dd if arm in shares.get(d, {})}
        sh[name] = share_summ(us)
    iu = {}
    for arm in ('P', 'D', 'C0V0'):
        per = {d: items[d][arm] for d in dd if arm in items.get(d, {})}
        uv, dr = inst_by_unit(per)
        iu[arm] = inst_summ(uv, dr)
    gate, deg, cp_lo, cp_hi, k, n = gate_from_share(
        {d: shares[d]['P']['VAL'] for d in dd if 'P' in shares.get(d, {})})
    sh['VAL_P'].update({'degenerate': deg, 'cp_lo': cp_lo, 'cp_hi': cp_hi,
                        'k': k, 'n_units': n})
    instxs = []
    for d in dd:
        vals = []
        for flags in items.get(d, {}).get('P', {}).values():
            v = inst_item_value(flags)
            if v is not None:
                vals.append(v)
        if vals:
            instxs.append(sum(vals) / len(vals))
    dec = decide(gate, e_vals, d_vals, instxs)
    return {'theta': th, 'e_vals': e_vals, 'e_units': e_units,
            'd_vals': d_vals, 'd_units': d_units, 'shares': sh,
            'inst': iu, 'gate': gate, 'dec': dec}

def load_match(path, expect_prefix='b8735393'):
    import hashlib as _h
    h = _h.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    assert h.hexdigest().startswith(expect_prefix), h.hexdigest()
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location('arbn_match_A', path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def arbn_parse(row):
    cell = str(row.get('cell'))
    parts = cell.split('.')
    edit, arm = parts[0], parts[1] if len(parts) > 1 else ('', '')
    m = row.get('meta') or {}
    return str(row.get('doc')), str(m.get('cluster')), edit, arm, m

def arbn_row_class(row, M):
    m = row.get('meta') or {}
    a = row.get('answer_raw')
    if a is None:
        return 'none', arbn_first_class(m.get('value_p1'), m.get('a1'), m.get('a2'), M.classify)
    return M.classify(a, m.get('a1'), m.get('a2')), arbn_first_class(
        m.get('value_p1'), m.get('a1'), m.get('a2'), M.classify)

def arbn_gold_class(row, M):
    m = row.get('meta') or {}
    g = row.get('gold')
    if g is None:
        return None
    if str(g) == str(m.get('a1')):
        return 'a1'
    if str(g) == str(m.get('a2')):
        return 'a2'
    return M.classify(g, m.get('a1'), m.get('a2'))

def derive_arbn(path, done, M):
    _, rows, dups = load_rows(path)
    files = {'rows': {'sha16': sha16(path),
                      'rows': sum(1 for _ in open(path)),
                      'unique': len(rows), 'done_rows': done.get('rows')}}
    grp = defaultdict(list)
    inst_of = {}
    for r in rows:
        inst, clus, edit, arm, _ = arbn_parse(r)
        inst_of[inst] = clus
        grp[(inst, arm, edit)].append(r)
    insts = sorted(inst_of)
    # completeness: any (inst,arm,edit) present with <12 rows
    present = defaultdict(set)
    for (i, a, e) in grp:
        present[i].add((a, e))
    incomplete = []
    for i in insts:
        for (a, e) in present[i]:
            if len(grp[(i, a, e)]) < 12:
                incomplete.append(i + '.' + a + '.' + e)
    per = {}
    for i in insts:
        edits = sorted({e for (ii, a, e) in grp if ii == i and e != 'contra'})
        d = {'cluster': inst_of[i], 'edits': edits, 'lr': {}, 'share': {},
             'inst_items': {}, 'solv_acc': None, 'solv_n': 0}
        for arm in ('P', 'D', 'V0'):
            cc = [int(r.get('completion_tokens', 0)) for r in grp.get((i, arm, 'contra'), [])]
            ag = []
            for e in edits:
                g = [int(r.get('completion_tokens', 0)) for r in grp.get((i, arm, e), [])]
                if g:
                    ag.append(g)
            d['lr'][arm] = unit_lr(cc, ag) if (cc and ag) else None
            crows = grp.get((i, arm, 'contra'), [])
            if crows:
                cls = [arbn_row_class(r, M) for r in crows]
                n = len(cls)
                d['share'][arm] = {
                    'VAL': sum(1 for c, f in cls if c in ('a1', 'a2')) / n,
                    'CONF': sum(1 for c, f in cls if c == 'conflict') / n,
                    'POS1': sum(1 for c, f in cls if c == f) / n}
                per_item = defaultdict(list)
                for r in crows:
                    per_item.setdefault(str(r.get('key')), [])
                for r in crows:
                    c, f = arbn_row_class(r, M)
                    if c in ('a1', 'a2'):
                        per_item[str(r.get('key'))].append(c == f)
                d['inst_items'][arm] = per_item
        vrows = [r for e in edits for r in grp.get((i, 'V0', e), [])]
        if vrows:
            gc = [arbn_gold_class(r, M) for r in vrows]
            rc = [arbn_row_class(r, M)[0] for r in vrows]
            d['solv_acc'] = sum(1 for c, g in zip(rc, gc) if c == g) / len(vrows)
            d['solv_n'] = len(vrows)
        per[i] = d
    return files, dups, incomplete, per, inst_of, grp

def arbn_articles(per, inst_of):
    arts = sorted(set(inst_of.values()))
    members = {a: [i for i in sorted(per) if inst_of[i] == a] for a in arts}
    art = {}
    for a in arts:
        ms = members[a]
        lr, muc, mug = {}, {}, {}
        for arm in ('P', 'D', 'V0'):
            vs = [(i, per[i]['lr'][arm][2]) for i in ms if per[i]['lr'].get(arm)]
            if vs:
                lr[arm] = sum(v for _, v in vs) / len(vs)
                muc[arm] = sum(per[i]['lr'][arm][0] for i, _ in vs) / len(vs)
                mug[arm] = sum(per[i]['lr'][arm][1] for i, _ in vs) / len(vs)
            else:
                lr[arm] = None
                muc[arm] = None
                mug[arm] = None
        sh = {}
        for arm in ('P', 'D', 'V0'):
            vs = [per[i]['share'][arm] for i in ms if arm in per[i]['share']]
            if vs:
                sh[arm] = {k: sum(v[k] for v in vs) / len(vs) for k in ('VAL', 'CONF', 'POS1')}
        tot_n = sum(per[i]['solv_n'] for i in ms)
        acc = None
        if tot_n:
            acc = sum((per[i]['solv_acc'] or 0) * per[i]['solv_n'] for i in ms) / tot_n
        art[a] = {'lr': lr, 'mu_c': muc, 'mu_g': mug, 'share': sh,
                  'solv_acc': acc, 'solv_n': tot_n, 'members': ms}
    return art

def build_arbc(files, dups, incomplete, groups, rg, unit, shares, items, solv):
    out = {'files': files, 'dups': dups, 'incomplete': incomplete}
    cell = {}
    for (d, arm, edit), rs in groups.items():
        cell.setdefault(arm + '.' + edit, []).extend(rs)
    out['cell'] = {k: cell_leaf(v) for k, v in cell.items()}
    refc = {}
    for (d, edit), rs in rg.items():
        refc.setdefault('C0V0.' + edit, []).extend(rs)
    for k, v in refc.items():
        out['cell'][k] = cell_leaf(v)
    out['unit'] = {d: {a: ({'mu_c': t[0], 'mu_g': t[1], 'LR': t[2]} if t else
                           {'mu_c': None, 'mu_g': None, 'LR': None})
                       for a, t in unit.get(d, {}).items()} for d in unit}
    keep_all = sorted(unit)
    flagged = sorted([d for d in unit if (solv.get(d, {}).get('acc') is None or
                                          solv[d]['acc'] < SENS_T)])
    keep_sens = [d for d in keep_all if d not in flagged]
    res = {}
    for name, keep in (('all', keep_all), ('sens', keep_sens)):
        res[name] = arbc_set(sorted(unit), unit, shares, items, solv, keep)
    out['solv'] = {d: solv[d] for d in solv}
    out['solv_flagged'] = flagged
    for name in ('all', 'sens'):
        r = res[name]
        e, d_ = r['dec']['e'], r['dec']['d']
        eu = {u: (unit[u]['C0V0'][2] - unit[u]['P'][2]) for u in r['e_units']}
        du = {u: (unit[u]['P'][2] - unit[u]['D'][2]) for u in r['d_units']}
        r['effect_E_P'] = {**e, 'unit': eu, 'cross_run': True}
        r['effect_D_P'] = {**d_, 'unit': du, 'cross_run': False}
    cells_used = [v for k, v in out['cell'].items()]
    bf = any((v.get('cap_share') or 0) > 0.05 for v in cells_used)
    verdict = {}
    for name in ('all', 'sens'):
        r = res[name]
        verdict[name] = {'gate': r['gate'], 'p_suff': r['dec']['p_suff'],
                         'p_vs_d': r['dec']['p_vs_d'],
                         'instability': r['dec']['instability'],
                         'bound_flag': bool(bf)}
    names = ['gate', 'p_suff', 'p_vs_d', 'instability', 'bound_flag']
    verdict['unstable'] = [n for n in names
                           if verdict['all'][n] != verdict['sens'][n]]
    out['res'] = res
    out['verdict'] = verdict
    return out

def arbn_cell_leaves(grp, M):
    by = defaultdict(list)
    for (i, arm, edit), rs in grp.items():
        by[arm + '.' + edit].extend(rs)
    out = {}
    for k, rs in by.items():
        n = len(rs)
        units = sorted({str((r.get('meta') or {}).get('cluster')) for r in rs})
        ct = [int(r.get('completion_tokens', 0)) for r in rs]
        cc = Counter(arbn_row_class(r, M)[0] for r in rs)
        cap = sum(1 for r in rs if str(r.get('finish_reason')) == 'length')
        out[k] = {'n': n, 'nunits': len(units),
                  'ct_mean': (sum(ct) / n) if n else None,
                  'a1': cc.get('a1', 0), 'a2': cc.get('a2', 0),
                  'conflict': cc.get('conflict', 0), 'both': cc.get('both', 0),
                  'neither': cc.get('neither', 0), 'none': cc.get('none', 0),
                  'length_n': sum(1 for r in rs if r.get('answer_raw') is not None),
                  'cap_share': (cap / n) if n else None}
    return out

def build_arbn(files, dups, incomplete, per, inst_of, grp, M):
    art = arbn_articles(per, inst_of)
    flagged = sorted([a for a in art if (art[a]['solv_acc'] is None or
                                         art[a]['solv_acc'] < SENS_T)])
    keep_all = sorted(art)
    keep_sens = [a for a in keep_all if a not in flagged]
    res = {'all': arbn_set(art, per, keep_all),
           'sens': arbn_set(art, per, keep_sens)}
    out = {'files': files, 'dups': dups, 'incomplete': incomplete,
           'cell': arbn_cell_leaves(grp, M),
           'unit': {a: {arm: {'mu_c': art[a]['mu_c'].get(arm),
                              'mu_g': art[a]['mu_g'].get(arm),
                              'LR': art[a]['lr'].get(arm)}
                         for arm in ('P', 'D', 'V0')} for a in art},
           'solv': {a: {'acc': art[a]['solv_acc'], 'n': art[a]['solv_n']}
                    for a in art},
           'solv_flagged': flagged, 'res': res}
    for name in ('all', 'sens'):
        r = res[name]
        eu = {u: (art[u]['lr']['V0'] - art[u]['lr']['P']) for u in r['e_units']}
        du = {u: (art[u]['lr']['P'] - art[u]['lr']['D']) for u in r['d_units']}
        r['effect_E_P'] = {**r['dec']['e'], 'unit': eu, 'cross_run': False}
        r['effect_D_P'] = {**r['dec']['d'], 'unit': du, 'cross_run': False}
    bf = any((v.get('cap_share') or 0) > 0.05 for v in out['cell'].values())
    verdict = {}
    for name in ('all', 'sens'):
        r = res[name]
        verdict[name] = {'gate': r['gate'], 'p_suff': r['dec']['p_suff'],
                         'p_vs_d': r['dec']['p_vs_d'],
                         'instability': r['dec']['instability'],
                         'bound_flag': bool(bf)}
    names = ['gate', 'p_suff', 'p_vs_d', 'instability', 'bound_flag']
    verdict['unstable'] = [n for n in names
                           if verdict['all'][n] != verdict['sens'][n]]
    out['verdict'] = verdict
    return out

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--st', default='/path/to/data/msa/st')
    ap.add_argument('--out', default='keys_A.json')
    a = ap.parse_args()
    assert arbc_selftest() and stats_selftest()
    M = load_match('/path/to/data/msa/wikicontra/arbn_final/arbn_match.py')
    st = a['st'] if isinstance(a, dict) else a.st
    outp = a['out'] if isinstance(a, dict) else a.out
    res = {}
    # ARB-C
    p1 = st + '/arbc/k2h7b_p1/rows.jsonl'
    dp1 = done_val(st + '/arbc/k2h7b_p1/DONE')
    prefs = [st + '/arbc/k2h7b/shard%d/rows.jsonl' % s for s in (1, 2, 3, 4)]
    files, dups, inc, groups, rg = derive_arbc(p1, prefs, dp1)
    if inc:
        res['arbc'] = {'files': files, 'dups': dups, 'incomplete': inc,
                       'verdict': 'INCOMPLETE-NO-DERIVE'}
    else:
        docs, unit, shares, items, solv = arbc_units(groups, rg)
        res['arbc'] = build_arbc(files, dups, inc, groups, rg, unit,
                                 shares, items, solv)
    # ARB-N strata
    for tag, sp in (('arbn_two', st + '/arbn/k2h7b_p1/shard_two/rows.jsonl'),
                    ('arbn_one', st + '/arbn/k2h7b_p1/shard_one/rows.jsonl')):
        d = done_val(sp.rsplit('/', 1)[0] + '/DONE')
        files, dups, inc, per, inst_of, grp = derive_arbn(sp, d, M)
        if inc:
            res[tag] = {'files': files, 'dups': dups, 'incomplete': inc,
                        'verdict': 'INCOMPLETE-NO-DERIVE'}
        else:
            res[tag] = build_arbn(files, dups, inc, per, inst_of, grp, M)
    with open(outp, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True, default=str)
    for corp in ('arbc', 'arbn_two', 'arbn_one'):
        v = res[corp].get('verdict', {})
        print(corp, json.dumps(v, sort_keys=True))

def arbn_set(art, per, keep=None):
    keep = sorted(art) if keep is None else [a for a in sorted(art) if a in keep]
    th = {}
    for arm in ('P', 'D', 'V0'):
        xs = [(a, art[a]['lr'][arm]) for a in keep if art[a]['lr'].get(arm) is not None]
        s = summ([v for _, v in xs], arm == 'P')
        s['relcost'] = math.exp(s['mean']) if s['mean'] is not None else None
        if arm != 'P':
            s['cib3_lo'], s['cib3_hi'] = None, None
        th[arm] = {**s, 'units': [a for a, _ in xs]}
    e_vals, e_u, d_vals, d_u = [], [], [], []
    for a in keep:
        lr = art[a]['lr']
        if lr.get('V0') is not None and lr.get('P') is not None:
            e_vals.append(lr['V0'] - lr['P'])
            e_u.append(a)
        if lr.get('P') is not None and lr.get('D') is not None:
            d_vals.append(lr['P'] - lr['D'])
            d_u.append(a)
    sh = {}
    for name, arm, key in (('VAL_P', 'P', 'VAL'), ('CONF_P', 'P', 'CONF'),
                           ('POS1_P', 'P', 'POS1'), ('VAL_D', 'D', 'VAL'),
                           ('POS1_D', 'D', 'POS1')):
        us = {a: art[a]['share'][arm][key] for a in keep if arm in art[a]['share']}
        sh[name] = share_summ(us)
    iu = {}
    for arm in ('P', 'D', 'V0'):
        uv, dr = {}, 0
        for a in keep:
            ivals = []
            for i in art[a]['members']:
                for flags in per[i]['inst_items'].get(arm, {}).values():
                    v = inst_item_value(flags)
                    if v is None:
                        dr += 1
                    else:
                        ivals.append(v)
            if ivals:
                # article value = mean of its instance-item values
                # (single item per instance here)
                ms = []
                for i in art[a]['members']:
                    vv = [inst_item_value(f) for f in per[i]['inst_items'].get(arm, {}).values()]
                    vv = [v for v in vv if v is not None]
                    if vv:
                        ms.append(sum(vv) / len(vv))
                uv[a] = sum(ms) / len(ms) if ms else None
        uv = {a: [v] for a, v in uv.items() if v is not None}
        iu[arm] = inst_summ(uv, dr)
    gate, deg, cp_lo, cp_hi, k, n = gate_from_share(
        {a: art[a]['share']['P']['VAL'] for a in keep if 'P' in art[a]['share']})
    sh['VAL_P'].update({'degenerate': deg, 'cp_lo': cp_lo, 'cp_hi': cp_hi,
                        'k': k, 'n_units': n})
    instxs = []
    for a in keep:
        ms = []
        for i in art[a]['members']:
            vv = [inst_item_value(f) for f in per[i]['inst_items'].get('P', {}).values()]
            vv = [v for v in vv if v is not None]
            if vv:
                ms.append(sum(vv) / len(vv))
        if ms:
            instxs.append(sum(ms) / len(ms))
    dec = decide(gate, e_vals, d_vals, instxs)
    return {'theta': th, 'e_vals': e_vals, 'e_units': e_u, 'd_vals': d_vals,
            'd_units': d_u, 'shares': sh, 'inst': iu, 'gate': gate,
            'dec': dec}


if __name__ == '__main__':
    main()















