#!/usr/bin/env python3
"""W459 v19j P3b check: every number typed into the filled P3b slots is recomputed
from analysis/p3b/p3b.json and asserted present in the v19j sources. Prints PASS/FAIL."""
import json, sys
ROOT = '/path/to/repo/'
P = json.load(open(ROOT + 'analysis/p3b/p3b.json'))
V = ROOT + 'analysis/v19j/'
RES = []
def src(f):
    return open(V + f).read().replace('\n', ' ')
def check(name, s, fname):
    ok = s in src(fname)
    RES.append((ok, name, s, fname))
def f2(x): return '%.2f' % x
def ci(r, lo, hi): return '%s [%s,%s]' % (f2(r), f2(lo), f2(hi))
M = ['anchor', 'gptoss20b', 'gptoss120b']
G = ['gptoss20b', 'gptoss120b']
# owner prose ranges (sec/p3.tex)
gd = [P[m][w]['C']['CLAIMdec'] for m in G for w in ('a', 'b')]
check('prose gptoss A0C/A0 range', '1.10–1.14×', 'sec/p3.tex')
assert min('%.2f' % c['ratio'] for c in gd) == '1.10' and max('%.2f' % c['ratio'] for c in gd) == '1.14'
assert max('%.2f' % c['ratio_hi'] for c in gd) == '1.22', [c['ratio_hi'] for c in gd]
check('prose ub cap', 'every upper bound at most 1.22×', 'sec/p3.tex')
gf = [P[m][w]['C']['FORMclaim'] for m in G for w in ('a', 'b')]
assert min('%.2f' % c['ratio'] for c in gf) == '1.00' and max('%.2f' % c['ratio'] for c in gf) == '1.08'
check('prose form range', '1.00–1.08×', 'sec/p3.tex')
inv = []
for m in G:
    for w in ('a', 'b'):
        c = P[m][w]['cross_A0C_A1']['C']
        inv.append(1 / c['ratio'])
assert min('%.1f' % v for v in inv) == '1.5' and max('%.1f' % v for v in inv) == '3.2', inv
check('prose bare-claim range', '1.5–3.2×', 'sec/p3.tex')
qa = [P['anchor'][w]['C']['CLAIMdec'] for w in ('a', 'b')]
assert min('%.2f' % c['ratio'] for c in qa) == '1.47' and max('%.2f' % c['ratio'] for c in qa) == '1.48'
check('prose anchor range', '1.47–1.48×', 'sec/p3.tex')
check('prose table ref', '(Table 17)', 'sec/p3.tex')
# Table 17 block cells (sec/tab_p3.tex)
for w in ('a', 'b'):
    s = ' & '.join(ci(P[m][w]['C']['CLAIMdec']['ratio'], P[m][w]['C']['CLAIMdec']['ratio_lo'], P[m][w]['C']['CLAIMdec']['ratio_hi']) for m in M)
    check('T17 A0C/A0 %s' % w, s, 'sec/tab_p3.tex')
    s = ' & '.join(ci(P[m][w]['C']['FORMclaim']['ratio'], P[m][w]['C']['FORMclaim']['ratio_lo'], P[m][w]['C']['FORMclaim']['ratio_hi']) for m in M)
    check('T17 A0C/I1 %s' % w, s, 'sec/tab_p3.tex')
    cells = []
    for m in M:
        c = P[m][w]['cross_A0C_A1']['C']
        cells.append(ci(1 / c['ratio'], 1 / c['ratio_hi'], 1 / c['ratio_lo']))
    check('T17 bare/A0C %s' % w, ' & '.join(cells), 'sec/tab_p3.tex')
    check('T17 across-runs %s' % w, 'wording %s, across runs' % w, 'sec/tab_p3.tex')
    am = {'a': 'A0Ca', 'b': 'A0Cb'}[w]
    s = ' & '.join('%.3f (%d)' % (P[m][w]['arms'][am]['F'], P[m][w]['arms'][am]['n_rows']) for m in M)
    check('T17 compliance %s' % w, s, 'sec/tab_p3.tex')
    for m in M:
        assert P[m][w]['arms'][am]['n_capped'] == 0, (m, w)
        assert P[m][w]['n_complete'] == 47 and P[m][w]['n_dropped'] == 0, (m, w)
# appendix design row + macro removal + no red text
check('app row text', 'the value from passage $k$, which is the only passage that states the operative fact, is the one to report (declarative decision with claim; follow-up run)', 'sec/tab_app_p3cells.tex')
for f in ('sec/p3.tex', 'sec/tab_app_p3cells.tex', 'sec/tab_p3.tex', 'main.tex'):
    t = open(V + f).read()
    for bad in ('\\PthreeBslot', '[[P3B]]', 'textcolor{red'):
        ok = bad not in t
        RES.append((ok, 'no %s in %s' % (bad, f), bad, f))
for ok, name, s, f in RES:
    print('%s  %-28s %-44s %s' % ('PASS' if ok else 'FAIL', name, s[:44], f))
bad = [r for r in RES if not r[0]]
print('\n%d checks, %d failed' % (len(RES), len(bad)))
sys.exit(1 if bad else 0)
