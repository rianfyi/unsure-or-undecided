"""v19i: recompute every Study 3 (47-article) contrast from the A_r2 article leaves,
with 95% t intervals (df=46) and Bonferroni simultaneous intervals over the
32-contrast family (4 contrasts x 4 models x 2 wordings), plus the extra
contrasts quoted in the text. Source: analysis/arbn3/confirm_out/A_r2/keys_A_<model>.json
(N.art.<id>.<arm>.<C|R>.LR = per-article log premium of the arm)."""
import json, math, sys
from scipy import stats
BASE = '/path/to/repo/analysis/arbn3/confirm_out/A_r2/'
MODELS = [('qwen', 'Qwen3.8-27B INT4'), ('gptoss20b', 'gpt-oss-20b'), ('olmo7t', 'Olmo-3-7B-Think'), ('gptoss120b', 'gpt-oss-120b')]
def leaves(d, arm, seg='C'):
    out = {}
    for k, v in d.items():
        p = k.split('.')
        if len(p) == 5 and p[0] == 'N' and p[1] == 'art' and p[3] == arm and p[4] == seg + '' and False:
            pass
    pre = 'N.art.'
    for k, v in d.items():
        if not k.startswith(pre):
            continue
        p = k.split('.')
        # N.art.<id>.<arm>.<seg>.LR
        if len(p) == 6 and p[3] == arm and p[4] == seg and p[5] == 'LR':
            out[p[2]] = v
    return out
def contrast(d, A, B, seg='C'):
    a, b = leaves(d, A, seg), leaves(d, B, seg)
    ids = sorted(set(a) & set(b))
    x = [a[i] - b[i] for i in ids if a[i] is not None and b[i] is not None]
    n = len(x); m = sum(x) / n
    sd = math.sqrt(sum((xi - m) ** 2 for xi in x) / (n - 1)); se = sd / math.sqrt(n)
    return n, m, se
def ci(m, se, n, q):
    t = stats.t.ppf(q, n - 1)
    return math.exp(m - t * se), math.exp(m + t * se)
# (label, A, B) per wording; wording a / b arm names
FAM = [('permission / directive', ('P', 'D'), ('Pb', 'Db')),
       ('permission / command', ('P', 'PD'), ('Pb', 'PDb')),
       ('permission / assertion', ('P', 'PA'), ('Pb', 'PAb')),
       ('assertion / command', ('PA', 'PD'), ('PAb', 'PDb'))]
EXTRA = [('directive / stated rule', ('D', 'V1'), ('Db', 'V1b')),
         ('unresolved / directive', ('V0', 'D'), ('V0', 'Db'))]
m_fam = 32
qs = 1 - 0.025 / m_fam
res = {}
for mk, mname in MODELS:
    d = json.load(open(BASE + 'keys_A_%s.json' % mk))
    for seg in ['C', 'R']:
        for lab, wa, wb in FAM + EXTRA:
            for w, (A, B) in (('a', wa), ('b', wb)):
                n, m, se = contrast(d, A, B, seg)
                lo, hi = ci(m, se, n, 0.975)
                slo, shi = ci(m, se, n, qs)
                res[(mname, seg, lab, w)] = dict(n=n, r=math.exp(m), lo=lo, hi=hi, slo=slo, shi=shi, logm=m)
    # unresolved / agreeing: mean of V0 LR
    for seg in ['C', 'R']:
        v = [x for x in leaves(d, 'V0', seg).values() if x is not None]
        n = len(v); m = sum(v) / n; sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)); se = sd / math.sqrt(n)
        lo, hi = ci(m, se, n, 0.975)
        res[(mname, seg, 'unresolved / agreeing', '-')] = dict(n=n, r=math.exp(m), lo=lo, hi=hi, logm=m)
        # share of log premium removed by the directive, per wording
        for w, D in (('a', 'D'), ('b', 'Db')):
            vd = [x for x in leaves(d, D, seg).values() if x is not None]
            md = sum(vd) / len(vd)
            res[(mname, seg, 'share removed by directive', w)] = dict(n=len(vd), share=(m - md) / m)
if __name__ == '__main__':
    for k, v in res.items():
        if 'share' in v:
            print('%-18s %s %-28s %s  share=%.4f' % (k[0], k[1], k[2], k[3], v['share']))
        elif 'slo' in v:
            print('%-18s %s %-26s %s n=%d  %.3f [%.3f,%.3f] sim[%.3f,%.3f]%s' % (k[0], k[1], k[2], k[3], v['n'], v['r'], v['lo'], v['hi'], v['slo'], v['shi'], '' if (v['slo'] > 1 or v['shi'] < 1) else '  <-- sim includes 1'))
        else:
            print('%-18s %s %-26s %s n=%d  %.3f [%.3f,%.3f]' % (k[0], k[1], k[2], k[3], v['n'], v['r'], v['lo'], v['hi']))
    json.dump({'|'.join(k): v for k, v in res.items()}, open('/path/to/repo/analysis/v19i/verify/study3_contrasts.json', 'w'), indent=1)
