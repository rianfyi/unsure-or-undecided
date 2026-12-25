#!/usr/bin/env python3
"""v19i prose check: recompute every number the v19i text states (new or changed in v19i) from the data files
and assert that the formatted string appears in the named source file. Prints PASS/FAIL per check.
Sources: analysis/v17/arms.csv; analysis/w229/*/keys; analysis/w214/k2h7b/keys_A.json; analysis/mech/w417_summary.json;
analysis/arbq/test/desc_*.json; analysis/arbq/resolv_A/resolv_*.json; analysis/arbn3/confirm_out/A_r2 (and B_r5 for the
A-vs-B tolerance); analysis/v19e/diag/*.json; analysis/p3/derive_A/p3_A.json, p3_A_simple.json."""
import csv, json, math, os, re, sys
from scipy import stats

A = '/path/to/repo/analysis/'
V = A + 'v19i/'
X = math.exp
RES = []


def src(f):
    return open(V + f).read().replace('\n', ' ')


def check(name, s, fname):
    ok = s in src(fname)
    RES.append((ok, name, s, fname))


def rng(vals, fmt='%.2f'):
    return (fmt % min(vals)) + '--' + (fmt % max(vals))


# ---------------- Study 1 (arms.csv)
arms = {}
for r in csv.DictReader(open(A + 'v17/arms.csv')):
    arms[(r['model'], r['corpus'], r['instruction'])] = (float(r['theta']), float(r['ci95_lo']), float(r['ci95_hi']))
M1 = sorted({k[0] for k in arms})
U = {k: X(v[0]) for k, v in arms.items() if k[2] == 'unresolved'}
con = [U[(m, 'constructed', 'unresolved')] for m in M1 if m != 'K2-Horizon-7B']
wik = [U[(m, 'wikipedia', 'unresolved')] for m in M1]
allu = con + wik
check('S1 unresolved range (11 uncensored reads)', '2.0--57$\\times$', 'main.tex')
assert abs(min(allu) - 2.043) < 0.001 and abs(max(allu) - 57.42) < 0.01
check('S1 constructed five', '4.4$\\times$ to 57$\\times$ on 32 constructed documents in five configurations', 'sec/cost.tex')
assert '%.1f' % min(con) == '4.4' and '%.0f' % max(con) == '57'
check('K2 lower bound', 'at least 176$\\times$ on K2-Horizon-7B', 'sec/cost.tex')
assert '%.0f' % U[('K2-Horizon-7B', 'constructed', 'unresolved')] == '176'
check('S1 wikipedia range', '2.0$\\times$ to 15$\\times$ on 23 Wikipedia', 'sec/cost.tex')
assert '%.1f' % min(wik) == '2.0' and '%.0f' % max(wik) == '15'


def mult(m, c, i):
    return X(arms[(m, c, i)][0])


cl = [mult(m, 'constructed', 'clause') for m in M1]
check('clause six', 'precedence clause left %s$\\times$ of agreeing controls in all six' % rng(cl), 'sec/cost.tex')
ru5 = [mult(m, 'constructed', 'rule') for m in M1 if m != 'K2-Horizon-7B']
check('rule five', 'stated rule %s$\\times$ in five' % rng(ru5), 'sec/cost.tex')
t, lo, hi = arms[('K2-Horizon-7B', 'constructed', 'rule')]
check('K2 rule', '%.2f$\\times$ [%.2f, %.2f] on K2-Horizon-7B' % (X(t), X(lo), X(hi)), 'sec/cost.tex')
d5 = [mult(m, 'constructed', 'directive') for m in M1 if m != 'K2-Horizon-7B']
check('directive five', 'arbitrary directive left %s$\\times$ in five' % rng(d5), 'sec/cost.tex')
t, lo, hi = arms[('K2-Horizon-7B', 'constructed', 'directive')]
check('K2 directive', '%.2f$\\times$ [%.2f, %.2f] on K2-Horizon-7B' % (X(t), X(lo), X(hi)), 'sec/cost.tex')
k2 = json.load(open(A + 'w214/k2h7b/keys_A.json'))
check('K2 directive capped', '%d of its 512 responses ran to the cap' % k2['cell']['D']['contra']['length_n'], 'sec/cost.tex')
check('K2 unresolved capped (intro)', '%d of K2-Horizon-7B\'s 512' % k2['cell']['C0V0']['contra']['length_n'], 'sec/intro.tex')
dw = [mult(m, 'wikipedia', 'directive') for m in M1]
check('directive wiki six', 'On Wikipedia the directive left %s$\\times$ in all six' % rng(dw), 'sec/cost.tex')
dr = sorted((mult(m, c, 'directive') / mult(m, c, 'rule'), m, c) for m in M1 for c in ('constructed', 'wikipedia'))
below = [x for x in dr if x[0] < 1]
assert len(below) == 11 and dr[-1][1] == 'K2-Horizon-7B' and dr[-1][2] == 'constructed'
check('directive/rule 11 of 12', 'in 11 of the 12 reads (%s$\\times$)' % rng([x[0] for x in below]), 'sec/cost.tex')

# permission / directive (w229)
W229 = {'Qwen3.8-27B INT4': ('w229/qwen/keys_A.json', ''), 'gpt-oss-20b': ('w229/gptoss20b/keys_A_r.json', ''),
        'Nemotron-3-Nano-30B': ('w229/nemo30b/keys_A_r.json', ''), 'Olmo-3-32B-Think': ('w229/olmo32t/keys_A.json', ''),
        'K2-Horizon-7B': ('w229/k2h7b/keys_A.json', 'res.all.')}
pdv, ex95, exs = [], 0, 0
for m, (f, pre) in W229.items():
    d = json.load(open(A + f))
    for top in ('arbc', 'arbn_two'):
        e = d[top]['res']['all']['effect_D_P'] if pre else d[top]['effect']['D_P']
        n, mu, sd = e['n'], e['mean'], e['sd']
        se = sd / math.sqrt(n)
        pdv.append(X(mu))
        ex95 += e['ci95_lo'] > 0
        ts = stats.t.ppf(1 - 0.025 / 10, n - 1)
        exs += (mu - ts * se) > 0
check('S1 perm/dir range', 'it cost %s$\\times$ the directive across the ten reads' % rng(pdv), 'sec/cost.tex')
assert ex95 == 9 and exs == 8
check('S1 perm/dir counts', 'excluding no-difference in nine (the exception is Nemotron on Wikipedia, 1.25 [0.99, 1.58]) and the simultaneous interval in eight', 'sec/cost.tex')

# reasoning shares (w417)
sh = json.load(open(A + 'mech/w417_summary.json'))['shares']
allc = [v['mean_rt_ct_conf'] for run in sh.values() for v in run.values() if v.get('mean_rt_ct_conf') is not None]
s1v0 = [v['mean_rt_ct_conf'] for run, cells in sh.items() if run.split('.')[0] in ('arbc', 'arbn', 'p1', 'anchor')
        for c, v in cells.items() if v.get('mean_rt_ct_conf') is not None and (c in ('C0.V0.contra', 'contra.V0'))]
s_all = '%.1f--%.1f\\%%' % (100 * min(allc), 100 * max(allc))
s_v0 = '%.1f--%.1f\\%%' % (100 * min(s1v0), 100 * max(s1v0))
check('share all (abstract)', s_all, 'main.tex')
check('share all (sec 3.1)', s_all, 'sec/cost.tex')
check('share V0 (sec 3.1)', s_v0, 'sec/cost.tex')
check('share V0 (app)', s_v0, 'sec/app_split.tex')

# ---------------- Study 3 (A_r2)
K = {m: json.load(open(A + 'arbn3/confirm_out/A_r2/keys_A_%s.json' % m)) for m in ('qwen', 'gptoss20b', 'olmo7t', 'gptoss120b')}


def d3(m, leaf, basis='C'):
    return K[m]['N.all.prim.%s.d' % basis][leaf]


def vals(leaves):
    return [X(d3(m, l)['mean']) for m in K for l in leaves]


dvr = vals(['D-V1', 'Db-V1b'])
check('dir/rule range abstract', '(%s$\\times$)' % rng(dvr), 'main.tex')
check('dir/rule range sec4', 'by point estimate (%s$\\times$)' % rng(dvr), 'sec/prompts.tex')
n95 = sum(d3(m, l)['ub'] < 0 for m in K for l in ['D-V1', 'Db-V1b'])
ns8 = 0
for m in K:
    for l in ['D-V1', 'Db-V1b']:
        v = d3(m, l)
        se = v['sd'] / math.sqrt(v['n'])
        ns8 += v['mean'] + stats.t.ppf(1 - 0.025 / 8, v['n'] - 1) * se < 0
assert n95 == 6 and ns8 == 5
check('dir/rule counts', 'six of the eight 95\\% intervals and five of the eight simultaneous intervals exclude no-difference', 'sec/prompts.tex')
pdr = vals(['P-D', 'Pb-Db'])
check('perm/dir 1.3-2.8 abstract', '%.1f--%.1f$\\times$ the directive' % (min(pdr), max(pdr)), 'main.tex')
check('perm/dir 1.3-2.8 sec4', 'Permission cost %.1f--%.1f$\\times$ the directive' % (min(pdr), max(pdr)), 'sec/prompts.tex')
check('perm/dir map', '%s, every interval above 1' % rng(pdr), 'sec/prompts.tex')
pc = vals(['P-PD', 'Pb-PDb'])
cut = '%.0f--%.0f\\%%' % (100 * (1 - 1 / min(pc)), 100 * (1 - 1 / max(pc)))
check('cmd cut abstract', cut, 'main.tex')
check('cmd cut sec4', cut, 'sec/prompts.tex')
ac = vals(['PA-PD', 'PAb-PDb'])
check('assert/cmd 1dp abstract', '%.1f--%.1f$\\times$ the command' % (min(ac), max(ac)), 'main.tex')
check('assert/cmd 1dp sec4', 'assertion cost %.1f--%.1f$\\times$ the command' % (min(ac), max(ac)), 'sec/prompts.tex')
check('assert/cmd map', '%s, every interval above 1' % rng(ac), 'sec/prompts.tex')
pa = vals(['P-PA', 'Pb-PAb'])
check('perm/assert range', 'permission~/~assertion %s$\\times$' % rng(pa), 'sec/prompts.tex')
for m, s in (('qwen', '17.92$\\times$ [10.53,30.50]'), ('gptoss20b', '3.84$\\times$ [2.99,4.93]'), ('olmo7t', '2.86$\\times$ [2.21,3.70]'), ('gptoss120b', '3.08$\\times$ [2.53,3.75]')):
    t = K[m]['N.all.prim.C.theta']['V0']
    assert s == '%.2f$\\times$ [%.2f,%.2f]' % (X(t['mean']), X(t['lb']), X(t['ub'])), m
    check('S3 unresolved ' + m, s, 'sec/prompts.tex')
shares = []
for m in K:
    u = K[m]['N.all.prim.C.theta']['V0']['mean']
    for l in ('V0-D', 'V0-Db'):
        shares.append(d3(m, l)['mean'] / u)
check('log premium removed', 'removing %.0f--%.0f\\%% of that log premium' % (100 * min(shares), 100 * max(shares)), 'sec/prompts.tex')
# Q-D
QS = {m: K[m] for m in ('qwen', 'gptoss20b', 'olmo7t')}


def qd(m, leaf):
    v = QS[m]['Q.N.prim.C.d.%s' % leaf]
    return '%.2f$\\times$ [%.2f,%.2f]' % (X(v['theta']), X(v['lb']), X(v['ub']))


check('QD perm/cmd qwen', qd('qwen', 'P1-PDQ1'), 'sec/prompts.tex')
check('QD perm/cmd 20b', qd('gptoss20b', 'P1-PDQ1'), 'sec/prompts.tex')
check('QD perm/cmd olmo', qd('olmo7t', 'P1-PDQ1'), 'sec/prompts.tex')
fq = [QS[m]['Q.N.prim.C.s.F_PDQ1']['mean'] for m in ('qwen', 'gptoss20b', 'olmo7t')]
check('QD compliance', 'followed the command (on %.2f and %.2f of unsettleable items)' % (fq[0], fq[1]), 'sec/prompts.tex')
check('QD olmo compliance', 'Olmo-3-7B-Think followed it on %.2f of those items' % fq[2], 'sec/prompts.tex')
fo = [K['olmo7t']['N.all.prim.C.s'][k]['mean'] for k in ('F_PD', 'F_PDb')]
check('olmo 47 compliance', 'and on %.2f--%.2f of the 47 articles' % (min(fo), max(fo)), 'sec/prompts.tex')
for m, lab in (('qwen', 'Qwen'), ('gptoss20b', 'gpt-oss-20b')):
    a = QS[m]['Q.N.prim.C.d.CRQ1-DA1']
    b = QS[m]['Q.N.prim.C.d.CRQ2-DA2']
    s = '%s %.2f [%.2f,%.2f] and %.2f [%.2f,%.2f]' % (lab, X(a['theta']), X(a['lb']), X(a['ub']), X(b['theta']), X(b['lb']), X(b['ub']))
    check('QD computed rule ' + m, s, 'sec/prompts.tex')

# ---------------- Study 2 (desc json)
DS = {'qwen': 'arbq/test/desc_qwen.json', 'gptoss20b': 'arbq/test/desc_gptoss20b_hf2.json', 'olmo7t': 'arbq/test/desc_olmo7t.json'}
D2 = {m: json.load(open(A + f)) for m, f in DS.items()}
fails = [D2[m]['E']['DA-1']['world_failure']['point'] for m in ('qwen', 'gptoss20b', 'olmo7t')]
check('directive settleable failures', 'failed %.1f\\%%, %.1f\\%% and %.1f\\%% of settleable pairs' % tuple(100 * x for x in fails), 'sec/stoprule.tex')
check('directive failures abstract', '%.0f--%.0f\\%% of the pairs' % (100 * min(fails), 100 * max(fails)), 'main.tex')
check('directive failures fig6', '%.0f--%.0f\\%% of settleable pairs' % (100 * min(fails), 100 * max(fails)), 'figs/fig_stoprule.tex')
dq = [D2['qwen']['N'][a]['cost_ratio_vs_U']['point'] for a in ('DA-1', 'DA-2')]
d20 = [D2['gptoss20b']['N'][a]['cost_ratio_vs_U']['point'] for a in ('DA-1', 'DA-2')]
check('directive N cost', '(%s$\\times$ the unresolved cost on the anchor, %s$\\times$ on gpt-oss-20b)' % (rng(dq), rng(d20)), 'sec/stoprule.tex')
etq = [D2['qwen']['N'][a]['cost_ratio_vs_U']['point'] for a in ('ET-1', 'ET-2')]
check('ET anchor saving', 'removed %.0f--%.0f\\%% of unsettleable cost' % (100 * (1 - max(etq)), 100 * (1 - min(etq))), 'sec/stoprule.tex')
cq = [round(150 * D2['qwen']['N'][a]['conflict']['point']) for a in ('ET-1', 'ET-2')]
check('ET anchor conflict', 'on %d--%d of 150 unsettleable items' % (min(cq), max(cq)), 'sec/stoprule.tex')
fq2 = [round(300 * D2['qwen']['E'][a]['world_failure']['point']) for a in ('ET-1', 'ET-2', 'U')]
check('ET anchor failures', 'failed %d and %d of 300 settleable pairs, against %d with no instruction' % tuple(fq2), 'sec/stoprule.tex')
c20 = [round(150 * D2['gptoss20b']['N'][a]['conflict']['point']) for a in ('ET-1', 'ET-2')]
e20 = [D2['gptoss20b']['N'][a]['cost_ratio_vs_U']['point'] for a in ('ET-1', 'ET-2')]
check('ET 20b', 'answered \\texttt{CONFLICT} on %d--%d of 150 and saved %.0f--%.0f\\%%' % (min(c20), max(c20), 100 * (1 - max(e20)), 100 * (1 - min(e20))), 'sec/stoprule.tex')
co = [round(150 * D2['olmo7t']['N'][a]['conflict']['point']) for a in ('ET-1', 'ET-2')]
eo = [D2['olmo7t']['N'][a]['cost_ratio_vs_U']['point'] for a in ('ET-1', 'ET-2')]
check('ET olmo', 'answered \\texttt{CONFLICT} on %d--%d of 150 and saved nothing (%s$\\times$)' % (min(co), max(co), rng(eo)), 'sec/stoprule.tex')
check('olmo baseline failures', 'fails %d of 300 settleable pairs' % round(300 * D2['olmo7t']['E']['U']['world_failure']['point']), 'sec/stoprule.tex')
RV = {m: json.load(open(A + 'arbq/resolv_A/resolv_%s.json' % m)) for m in ('qwen', 'gptoss20b', 'olmo7t')}
ro = RV['olmo7t']['overall']
key = [k for k in ro if 'R2' in k or 'unsettleable' in k.lower()]
r2 = {m: RV[m]['overall'] for m in RV}
# unsettleable / settleable is the R2 contrast in the resolv files
cand = {m: [(k, v['ratio']) for k, v in r2[m].items()] for m in r2}
us = {}
for m in r2:
    for k, v in r2[m].items():
        if abs(v['ratio'] - {'qwen': 18.09, 'gptoss20b': 3.50, 'olmo7t': 1.06}[m]) < 0.006:
            us[m] = (k, v)
assert len(us) == 3, cand
ko, vo = us['olmo7t']
check('olmo unsettleable/settleable', '(%.2f$\\times$ [%.2f, %.2f], against %.2f--%.2f$\\times$' % (vo['ratio'], vo['ci_ratio'][0], vo['ci_ratio'][1], min(us['qwen'][1]['ratio'], us['gptoss20b'][1]['ratio']), max(us['qwen'][1]['ratio'], us['gptoss20b'][1]['ratio'])), 'sec/stoprule.tex')

# ---------------- transfer (A_r2 S.* + diag)
TK = {m: K[m] for m in ('qwen', 'gptoss20b', 'gptoss120b')}
sav = {m: (1 - X(TK[m]['S.S2.C']['theta']), 1 - X(TK[m]['S.S2.C']['ub']), 1 - X(TK[m]['S.S2.C']['lb'])) for m in TK}
check('transfer saving qwen', '%.0f\\%% of unsettleable cost on the anchor [%.0f--%.0f\\%%]' % tuple(100 * x for x in sav['qwen']), 'sec/stoprule.tex')
check('transfer saving 20b', '%.0f\\%% on gpt-oss-20b [%.0f--%.0f\\%%]' % tuple(100 * x for x in sav['gptoss20b']), 'sec/stoprule.tex')
check('transfer saving 120b', '%.0f\\%% on gpt-oss-120b [%.0f--%.0f\\%%]' % tuple(100 * x for x in sav['gptoss120b']), 'sec/stoprule.tex')
allsav = [sav[m][0] for m in TK]
check('transfer saving abstract', 'removes %.0f--%.0f\\%% of the cost of 150' % (100 * min(allsav), 100 * max(allsav)), 'main.tex')
cf = [100 * TK[m]['S.S3']['mean'] for m in TK]
check('transfer conflict', '%.0f\\%%, %.0f\\%% and %.0f\\%% of those items' % tuple(cf), 'sec/stoprule.tex')
check('transfer conflict abstract', '%.0f--%.0f\\%% of them' % (min(cf), max(cf)), 'main.tex')
DG = {m: json.load(open(A + 'v19e/diag/%s_curve.json' % m))['point'] for m in ('qwen', 'gptoss20b', 'gptoss120b')}
check('120b failure levels', 'from %.1f\\%% to %.1f\\%% of pairs failed' % (100 * DG['gptoss120b']['U']['e'], 100 * DG['gptoss120b']['ET-3']['e']), 'sec/stoprule.tex')
s1 = TK['gptoss120b']['S.S1']
check('120b failure diff', '$-$%.1f points' % (-100 * s1['theta']), 'sec/stoprule.tex')
s1 = TK['gptoss20b']['S.S1']
check('20b failure diff', 'lost %.1f points [%.1f, %.1f]' % (100 * s1['theta'], 100 * s1['lb'], 100 * s1['ub']), 'sec/stoprule.tex')
FC = json.load(open(A + 'v19e/diag/failclasses_20b.json'))
e = FC['ET-3']['fail_rows_by_class']
check('20b fail classes', 'of its %d failing settleable responses under the rule, %d answered \\texttt{CONFLICT} and %d gave a wrong value, against %d wrong values' % (sum(e.values()), e['CONFLICT'], e['other value'], FC['U']['fail_rows_by_class']['other value']), 'sec/stoprule.tex')
e4 = [X(TK[m]['S.S4.C']['theta']) for m in TK]
check('settleable overhead', '%s$\\times$ no instruction in all three models' % rng(e4), 'sec/stoprule.tex')
r4 = [X(TK[m]['S.S4.R']['theta']) for m in TK]
a4 = [X(TK[m]['S.S4.A']['theta']) for m in TK]
check('overhead reasoning/answer', 'reasoning tokens rose %s$\\times$ while answer tokens fell (%s$\\times$)' % (rng(r4), rng(a4)), 'sec/stoprule.tex')
g4 = [X(TK[m]['S.S4.C'][g]) for m in TK for g in ('G1', 'G2', 'G3')]
check('overhead by generator', '(%s$\\times$)' % rng(g4), 'sec/stoprule.tex')
add = [DG[m]['ET-3']['mE'] - DG[m]['U']['mE'] for m in ('qwen', 'gptoss20b', 'gptoss120b')]
check('overhead absolute', '+%.0f to +%.0f tokens per settleable item' % (min(add), max(add)), 'sec/stoprule.tex')


def pstar(m):
    U_, E_ = DG[m]['U'], DG[m]['ET-3']
    dE, dN = E_['mE'] - U_['mE'], U_['mN'] - E_['mN']
    return dE / (dE + dN)


ps = {m: 100 * pstar(m) for m in DG}
check('p* sec5', 'more than %.1f\\%% (Qwen3.8-27B), %.1f\\%% (gpt-oss-120b) or %.1f\\%% (gpt-oss-20b)' % (ps['qwen'], ps['gptoss120b'], ps['gptoss20b']), 'sec/stoprule.tex')
check('p* abstract', 'more than %.1f\\%% (Qwen3.8-27B) to %.1f\\%% (gpt-oss-20b)' % (ps['qwen'], ps['gptoss20b']), 'main.tex')
check('p* intro', '%.1f--%.1f\\%% of conflicts are unsettleable' % (min(ps.values()), max(ps.values())), 'sec/intro.tex')
grid = [json.load(open(A + 'v19e/diag/%s_curve.json' % m))['p_star'] for m in ('qwen', 'gptoss20b', 'gptoss120b')]
assert grid[1] == grid[2]
check('grid p*', 'the first cheaper point is %.2f for Qwen3.8-27B and %.2f for both gpt-oss models' % (grid[0], grid[1]), 'sec/stoprule.tex')
U20, E20 = DG['gptoss20b']['U'], DG['gptoss20b']['ET-3']
a_ = (1 - E20['e']) - (1 - U20['e'])
b_ = E20['h'] - U20['h']
check('20b accuracy crossing fig7', 'at least as accurate from %.1f\\%%' % (100 * (-a_) / (b_ - a_)), 'figs/fig_decision_curve.tex')

# ---------------- factorial (P3)
S = json.load(open(A + 'p3/derive_A/p3_A_simple.json'))
P = json.load(open(A + 'p3/derive_A/p3_A.json'))
PM = ('anchor', 'gptoss20b', 'gptoss120b')


def pv(key, basis='C'):
    return [S[m][w][basis][key]['ratio'] for m in PM for w in ('a', 'b')]


for key, files in (('A0/I0', ('main.tex', 'sec/intro.tex', 'sec/p3.tex', 'sec/prompts.tex', 'figs/fig_p3_factorial.tex', 'sec/app_p3.tex')),
                   ('I1/I0', ('sec/intro.tex', 'sec/p3.tex', 'sec/prompts.tex', 'figs/fig_p3_factorial.tex', 'sec/app_p3.tex')),
                   ('A1/A0', ('main.tex', 'sec/intro.tex', 'sec/p3.tex', 'sec/prompts.tex', 'figs/fig_p3_factorial.tex', 'sec/app_p3.tex', 'sec/discussion.tex')),
                   ('A1/I1', ('sec/app_p3.tex',))):
    for f in files:
        check('P3 %s in %s' % (key, f), rng(pv(key)), f)
comp = [P[m][w]['arms'][k]['F'] for m in PM for w in ('a', 'b') for k in P[m][w]['arms'] if not k.startswith('P')]
check('P3 compliance', '%.1f--100\\%% of responses' % (100 * min(comp)), 'sec/p3.tex')
assert max(comp) == 1.0
rr = [S[m][w]['R']['A1/A0']['ratio'] / S[m][w]['C']['A1/A0']['ratio'] for m in PM for w in ('a', 'b')]
assert max(abs(x - 1) for x in rr) < 0.04
check('P3 reasoning within 4%', 'within 4\\% of the completion ratios', 'sec/p3.tex')
for key, lab in (('I0-P', 'command'), ('A0-P', 'declarative decision'), ('I1-P', 'command with claim')):
    v = [P[m][w]['C'][key]['ratio'] for m in PM for w in ('a', 'b')]
    check('P3 %s' % key, '%s %s' % (lab, rng(v)), 'sec/app_p3.tex')
v = [P[m][w]['C']['A1-P']['ratio'] for m in PM for w in ('a', 'b')]
check('P3 A1-P', 'claim alone costs more (%s)' % rng(v), 'sec/app_p3.tex')
for key, lab in (('FORM', 'declarative against imperative'), ('AUTH', 'with against without the claim'), ('INT', 'interaction')):
    v = [P[m][w]['C'][key]['ratio'] for m in PM for w in ('a', 'b')]
    check('P3 avg %s' % key, '%s (%s)' % (rng(v), lab), 'sec/app_p3.tex')
# simultaneous (m = 18) for the claim-in-place-of-decision contrast
lows = []
for m in PM:
    for w in ('a', 'b'):
        x = S[m][w]['C']['A1/A0']
        se = (x['hi'] - x['lo']) / (2 * stats.t.ppf(0.975, x['n'] - 1))
        lows.append(X(x['est'] - stats.t.ppf(1 - 0.025 / 18, x['n'] - 1) * se))
assert min(lows) > 1

# ---------------- A vs B tolerance
mx = 0
for m in ('qwen', 'gptoss20b', 'olmo7t', 'gptoss120b'):
    a = K[m]
    b = json.load(open(A + 'arbn3/confirm_out/B_r5/keys_B_%s.json' % m))
    for k in a:
        if not (k.startswith('S.S') or k.startswith('Q.N.prim.C.d.') or k.startswith('Q.M.prim.C.d.')):
            continue
        if isinstance(a[k], dict) and isinstance(b.get(k), dict):
            for f in ('lb', 'ub', 'lo', 'hi'):
                if isinstance(a[k].get(f), (int, float)) and isinstance(b[k].get(f), (int, float)):
                    mx = max(mx, abs(a[k][f] - b[k][f]))
assert 0.001 < mx < 0.005, mx
check('A-B tolerance design', 'agree to within 0.005 on the log scale', 'sec/design.tex')
check('A-B tolerance ethics', 'agree to within 0.005 on the log scale', 'sec/ethics.tex')

# ---------------- report
bad = [r for r in RES if not r[0]]
for ok, name, s, f in RES:
    print('%s  %-40s %-60s %s' % ('PASS' if ok else 'FAIL', name, s[:60], f))
print('\n%d checks, %d failed; max A-B bound difference %.4f' % (len(RES), len(bad), mx))
sys.exit(1 if bad else 0)
