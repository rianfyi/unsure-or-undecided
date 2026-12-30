"""One function per table of the paper. Each returns a DataFrame of printed values, in the paper's order."""
import random

import numpy as np
import pandas as pd
from scipy.stats import beta

from .stats import (bootstrap, break_even, failure, load, log_premium, log_tokens, mean_tokens, pick, ratio, share,
                    world_cost)

QWEN, G20, G120 = 'Qwen3.8-27B-INT4', 'gpt-oss-20b', 'gpt-oss-120b'
NEMOTRON, OLMO32, OLMO7, K2 = 'Nemotron-3-Nano-30B', 'Olmo-3-32B-Think', 'Olmo-3-7B-Think', 'K2-Horizon-7B'
INITIAL = [QWEN, 'Qwen3.8-27B-bf16', G20, NEMOTRON, OLMO32, K2]
THREE = [QWEN, G20, G120]
CLOSED = ['Claude Haiku 5.5', 'Claude Sonnet 5.5', 'Claude Opus 5.5']
DECLINES = ['conflict', 'unsure']


def show(estimate, digits=2, sign='', scale=1, interval=True):
    """'1.35 [1.14, 1.60]', the form in which the paper prints an estimate."""
    v, low, high = (x * scale + 0. for x in estimate)
    text = f'{v:{sign}.{digits}f}'
    return f'{text} [{low:.{digits}f}, {high:.{digits}f}]' if interval else text


def table(rows, columns):
    return pd.DataFrame([r[1:] for r in rows], index=pd.Index([r[0] for r in rows], name='row'), columns=columns)


def sentence(d, condition, wording=None, **where):
    return pick(d, condition=condition, **({} if wording is None else {'wording': wording}), **where)


def removed(premium, reference):
    """Share of the reference log premium that a sentence removes."""
    return 1 - premium.mean() / reference.mean()


# Initial comparison

def initial_premiums():
    """Premiums of the 32 notes and 23 articles, for each model and sentence."""
    d, out = load('initial'), {}
    for source, setting in (('notes', 'notes'), ('articles', 'articles')):
        for model in INITIAL:
            for run in ('main', 'permission'):
                x = pick(d, setting=setting, model=model, run=run)
                for condition in x.condition.unique():
                    out[source, model, run, condition] = log_premium(pick(x, condition=condition))
    return out


def initial_comparison():
    p, rows = initial_premiums(), []
    for source in ('notes', 'articles'):
        for model in INITIAL:
            r = [show(ratio(p[source, model, 'main', c])) for c in ('unresolved', 'stated rule', 'directive')]
            if (source, model, 'permission', 'permission') in p:
                a, b = (p[source, model, 'permission', c] for c in ('permission', 'directive'))
                r += [show(ratio(a)), show(ratio(a, b))]
            else:
                r += ['-', '-']
            rows.append((f'{model}, {source}', *r))
    return table(rows, ['unresolved', 'stated rule', 'directive', 'permission', 'permission / directive'])


def capped_notes():
    d = pick(load('initial'), setting='notes', run='main', condition='unresolved', version='conflicting')
    return table([(m, int(pick(d, model=m).capped.sum()), len(pick(d, model=m))) for m in INITIAL], ['capped', 'responses'])


# Decision against source claim

def by_number(x):
    """Articles in the order of their page ids, which fixes the bootstrap draws."""
    return x.sort_index(key=lambda i: i.astype(int))


def extension_premiums():
    d = pick(load('extension'), setting='extension articles')
    return {(m, c, w[:1]): log_premium(x) for (m, c, w), x in d.groupby(['model', 'condition', 'wording'])}


def extension():
    p, models, rows = extension_premiums(), THREE + [OLMO7], []
    first = {m: p[m, 'unresolved', 'p'] for m in models}
    rows.append(('unresolved / agreeing', *(show(ratio(first[m])) for m in models)))
    for w in 'ab':
        rows.append((f'directive / agreeing, {w}', *(show(ratio(p[m, 'directive', w])) for m in models)))
    for a, b in (('permission', 'directive'), ('permission', 'command'), ('source claim', 'command'), ('directive', 'stated rule')):
        for w in 'ab':
            rows.append((f'{a} / {b}, {w}', *(show(ratio(p[m, a, w], p[m, b, w])) for m in models)))
    for c in ('directive', 'stated rule'):
        rows.append((f'removed by the {c} (%), a / b', *(' / '.join(f'{100 * removed(p[m, c, w], first[m]):.0f}' for w in 'ab') for m in models)))
    return table(rows, models)


def factorial():
    d = load('factorial')
    level = lambda run, m, c, w: log_tokens(pick(d[d.wording.str[:1] == w], run=run, model=m, condition=c))
    rows = []
    for a, b, run in (('declarative decision', 'command', 'main'), ('source claim', 'declarative decision', 'main'),
                      ('source claim', 'declarative decision with claim', 'follow-up')):
        for w in 'ab':
            rows.append((f'{a} / {b}, {w}', *(show(ratio(level('main', m, a, w), level(run, m, b, w))) for m in THREE)))
    return table(rows, THREE)


def crossed_premiums():
    return {k: log_premium(x) for k, x in load('crossed').groupby(['model', 'condition'])}


def removed_interval(a, b, seed=5800, n_draws=10_000):
    """Share of premium b that sentence a removes, with a bootstrap interval over articles."""
    a, b = by_number(a), by_number(b)
    i = np.random.default_rng(seed).integers(0, len(a), size=(n_draws, len(a)))
    low, high = np.percentile(1 - a.to_numpy()[i].mean(axis=1) / b.to_numpy()[i].mean(axis=1), [2.5, 97.5])
    return removed(a, b), low, high


def crossed():
    p, rows = crossed_premiums(), []
    names = {'decision': 'declarative decision', 'decision with claim': 'declarative decision with claim'}
    for c in ('no sentence', 'neutral clause', 'long neutral clause', 'decision', 'source claim', 'decision with claim'):
        rows.append((c, *(show(ratio(p[m, names.get(c, c)])) for m in THREE)))
    for a, b in (('declarative decision', 'neutral clause'), ('source claim', 'declarative decision')):
        rows.append((f'{a} / {b}', *(show(ratio(p[m, a], p[m, b]), 3) for m in THREE)))
    for b in ('neutral clause', 'no sentence'):
        rows.append((f'log premium removed by the decision, against {b}',
                     *(show(removed_interval(p[m, 'declarative decision'], p[m, b]), 3) for m in THREE)))
    return table(rows, THREE)


def trace_ratio(d, a, b):
    level = {c: log_tokens(pick(d, condition=c)) for c in (a, b)}
    return ratio(level[a], level[b])


def trace_intervention():
    d, rows = pick(load('trace_intervention'), setting='cut at the second value'), []
    for a, b in (('decision', 'neutral sentence'), ('decision', 'nothing'), ('neutral sentence', 'nothing'),
                 ('source claim', 'nothing'), ('source claim', 'decision')):
        rows.append((f'{a} / {b}', *(show(trace_ratio(pick(d, model=m), a, b)) for m in THREE)))
    return table(rows, THREE)


def switch_gain(model):
    """Extra switches between the two values in unresolved traces, against directive traces."""
    d = pick(load('extension'), setting='extension articles', version='conflicting', model=model, wording=['passages', 'a'])
    mean = {c: pick(d, condition=c).groupby('unit').switches.mean().astype(float) for c in ('unresolved', 'directive')}
    return article_bootstrap(mean['unresolved'] - mean['directive'])


def switches():
    """Moves between the two values in the reasoning: per trace, and per 1,000 reasoning tokens."""
    x = pick(load('crossed'), version='conflicting', capped=False, closed=True)
    rate = lambda m, c: (lambda y: (1000 * y.switches / y.reasoning_tokens).astype(float).groupby(y.unit).mean())(pick(x, model=m, condition=c))
    rows = [('per trace, unresolved - directive', *(show(switch_gain(m), 1, '+') for m in THREE)),
            ('per 1,000 tokens, decision - neutral clause',
             *(show(article_bootstrap(rate(m, 'declarative decision') - rate(m, 'neutral clause'))) for m in THREE))]
    return table(rows, THREE)


def article_bootstrap(x, seed=5551, n_draws=2_000):
    x, rng = list(by_number(x)), random.Random(seed)
    means = sorted(sum(x[rng.randrange(len(x))] for _ in x) / len(x) for _ in range(n_draws))
    return sum(x) / len(x), means[50], means[1949]


# Stopping rule

RULES = [('unresolved', 'documents'), ('stopping rule', 'ET-1'), ('stopping rule', 'ET-2'), ('directive', 'documents a'), ('licence', '')]


def known_answer_estimates():
    d, out = pick(load('known_answer'), run=''), {}
    for m in (QWEN, G20, OLMO7):
        for c, w in RULES:
            s, u = (sentence(d, c, w, model=m, version=v) for v in ('settleable', 'unsettleable'))
            base = sentence(d, 'unresolved', 'documents', model=m, version='unsettleable')
            out[m, c, w] = dict(failed=bootstrap(failure(s), share=True), cost=bootstrap(world_cost(u) - world_cost(base), transform=np.exp),
                                conflict=bootstrap(share(u, ['conflict']), share=True))
    return out


def known_answer():
    e, rows = known_answer_estimates(), []
    for c, w in RULES:
        r = []
        for m in (QWEN, G20, OLMO7):
            q = e[m, c, w]
            r += [show(q['failed'], 1, scale=100, interval=False), '1' if c == 'unresolved' else show(q['cost'], 3, interval=False),
                  show(q['conflict'], 1, scale=100, interval=False)]
        rows.append((f'{c}, {w}' if c == 'stopping rule' else c, *r))
    return table(rows, [f'{m}, {q}' for m in (QWEN, G20, OLMO7) for q in ('failed (%)', 'cost', 'CONFLICT (%)')])


def rule_against_unresolved(d, wording='ET-3'):
    x = {(c, v): sentence(d, c, w, version=v) for c, w in (('unresolved', 'documents'), ('stopping rule', wording)) for v in ('settleable', 'unsettleable')}
    change = lambda f, v: f(x['stopping rule', v]) - f(x['unresolved', v])
    return dict(cost_unsettleable=bootstrap(change(world_cost, 'unsettleable'), transform=np.exp),
                cost_settleable=bootstrap(change(world_cost, 'settleable'), transform=np.exp),
                conflict=bootstrap(share(x['stopping rule', 'unsettleable'], ['conflict']), share=True),
                failed_without=bootstrap(failure(x['unresolved', 'settleable']), share=True),
                failed_with=bootstrap(failure(x['stopping rule', 'settleable']), share=True),
                added_failure=bootstrap(change(failure, 'settleable')),
                break_even=break_even(*(mean_tokens(x[c, v]) for v in ('settleable', 'unsettleable') for c in ('stopping rule', 'unresolved'))))


def transfer():
    rows = []
    for m in THREE:
        e = rule_against_unresolved(pick(load('transfer'), model=m))
        no_change = e['added_failure'] == (0, 0, 0)     # no pair changes, so give the exact one-sided 97.5% bound
        added = f'0.0 (at most {100 * beta.ppf(.975, 1, 300):.2f})' if no_change else show(e['added_failure'], 1, scale=100)
        rows.append((m, show(e['cost_unsettleable']), show(e['conflict'], 0, scale=100), show(e['cost_settleable']), added))
    return table(rows, ['cost, unsettleable', 'CONFLICT (%)', 'cost, settleable', 'added pair failure (points)'])


def checks(d):
    """How often a stated check is right (%), on settleable and unsettleable items."""
    d = pick(d, condition='check step', check=['yes', 'no'], capped=False)
    right = d.check == d.version.map({'settleable': 'yes', 'unsettleable': 'no'})
    return list(100 * right.groupby([d.version, d.generator]).mean().groupby('version').mean())


def gap(d):
    """Unresolved token ratio of unsettleable to settleable items, on the worlds that have both versions."""
    d = sentence(d, 'unresolved', 'documents', run='')
    a, b = (world_cost(pick(d, version=v)) for v in ('unsettleable', 'settleable'))
    return bootstrap((a - b).dropna(), transform=np.exp)


def later_models(m):
    """The two models added last have unequal numbers of worlds per generator, so every world has equal weight."""
    d = pick(load('two_more_models'), model=m)
    mean = lambda s, c, v: pick(d, setting=s, condition=c, version=v).groupby('unit').completion_tokens.mean().astype(float)
    x = {(c, v): mean('evaluation', c, v) for c in ('stopping rule', 'unresolved') for v in ('settleable', 'unsettleable')}
    cost = lambda v: float(np.exp((np.log(x['stopping rule', v]) - np.log(x['unresolved', v])).mean()))
    log_mean = lambda v: np.log(mean('calibration', 'unresolved', v)).mean()
    e = pick(d, setting='evaluation')
    return dict(failed=[100 * failure(pick(e, condition=c, version='settleable')).mean() for c in ('unresolved', 'stopping rule')],
                cost_settleable=cost('settleable'), cost_unsettleable=cost('unsettleable'),
                conflict=100 * share(pick(e, condition='stopping rule', version='unsettleable'), ['conflict']).mean(),
                checks=checks(pick(d, setting='calibration')), gap=float(np.exp(log_mean('unsettleable') - log_mean('settleable'))))


def six_models():
    known, new, rows = load('known_answer'), load('transfer'), []
    for m in THREE + [OLMO7]:
        e = rule_against_unresolved(pick(new, model=m, run=''), 'ET-1' if m == OLMO7 else 'ET-3')
        c = checks(pick(new, model=m, run='check' if m == G20 else '')) if m in (G20, OLMO7) else None
        rows.append((m, ' -> '.join(show(e[k], 1, scale=100, interval=False) for k in ('failed_without', 'failed_with')),
                     show(e['cost_settleable'], interval=False), show(e['cost_unsettleable'], interval=False), show(e['conflict'], 0, scale=100, interval=False),
                     *(f'{v:.0f}' for v in c or []), *([] if c else ['-', '-']), show(gap(pick(known, model=m)), interval=False),
                     'none' if e['cost_unsettleable'][0] > 1 else f"{100 * e['break_even']:.1f}"))
    for m in (NEMOTRON, OLMO32):
        e = later_models(m)
        cheaper = e['cost_settleable'] < 1 and e['cost_unsettleable'] < 1
        rows.append((m, ' -> '.join(f'{v:.1f}' for v in e['failed']), f"{e['cost_settleable']:.2f}", f"{e['cost_unsettleable']:.2f}", f"{e['conflict']:.1f}",
                     *(f'{v:.0f}' for v in e['checks']), f"{e['gap']:.2f}", 'every share' if cheaper else 'none'))
    return table(rows, ['failure (%)', 'cost, settleable', 'cost, unsettleable', 'CONFLICT (%)', 'check correct, settleable (%)',
                        'check correct, unsettleable (%)', 'gap', 'break-even (%)'])


def repeated_value():
    """A third document repeats one value. The mix is 2/3 settleable, half of them with the wrong value repeated."""
    d = pick(load('repeated_value'), run='with abstention prompt')
    design = {'settleable': pd.Series(100, ['role', 'rate', 'cohort']), 'unsettleable': pd.Series(50, ['role', 'rate', 'cohort'])}
    third, columns = pick(d, setting='third document'), {}
    for m in THREE:
        x = {(c, v): pick(third, model=m, condition=c, version=v) for c in ('stopping rule', 'unresolved', 'abstention prompt') for v in design}
        rule = x['stopping rule', 'settleable']
        cost = lambda b: {v: world_cost(x['stopping rule', v]) - world_cost(x[b, v]) for v in design}
        mix = lambda b: {v: (w, cost(b)[v]) for v, w in (('settleable', 2 / 3), ('unsettleable', 1 / 3))}
        even = lambda b: break_even(*(mean_tokens(x[c, v]) for v in design for c in ('stopping rule', b)))
        wrong = failure(rule[rule.repeated != rule.correct]) - failure(rule[rule.repeated == rule.correct])
        columns[m] = [show(bootstrap({'settleable': (1, wrong)}, design=design), scale=100),
                      show(bootstrap(mix('unresolved'), design=design, transform=np.exp), 3),
                      show(bootstrap(mix('abstention prompt'), design=design, transform=np.exp), 3),
                      show(bootstrap({'settleable': (1, cost('abstention prompt')['settleable'])}, design=design, transform=np.exp), 3),
                      f"{100 * even('unresolved'):.0f}", f"{100 * even('abstention prompt'):.0f}"]
    return pd.DataFrame(columns, index=pd.Index(['rule failure, contradicted - supported (points)', 'rule / unresolved, cost per item', 'rule / abstention prompt, cost per item',
                                                 'rule / abstention prompt, settleable cost', 'break-even against unresolved (%)', 'break-even against the abstention prompt (%)'], name='row'))


# Baselines

def baselines():
    d, new, rows = load('baselines'), load('transfer'), []
    for c in ('directive', 'stopping rule', 'brevity', 'token budget', 'conflict handling', 'abstention prompt', 'reduced reasoning'):
        cells = {k: [] for k in ('article', 'failure', 'cost', 'declined')}
        for m in THREE:
            a = pick(d, setting='articles', model=m)
            cells['article'].append(show(ratio(log_tokens(pick(a, condition=c)), log_tokens(pick(a, version='agreeing 1'))), interval=False))
            if c == 'directive':
                for k in ('failure', 'cost', 'declined'):
                    cells[k].append('-')
                continue
            base = {v: sentence(new, 'unresolved', 'documents', model=m, version=v) for v in ('settleable', 'unsettleable')}
            x = {v: sentence(new, c, 'ET-3', model=m, version=v) if c == 'stopping rule' else pick(d, setting='worlds', model=m, condition=c, version=v) for v in base}
            added = 100 * bootstrap(failure(x['settleable']) - failure(base['settleable']))[0]
            cells['failure'].append(f'{added:+.1f}' if abs(added) > .05 else '0.0')
            cells['cost'].append(show(bootstrap(world_cost(x['unsettleable']) - world_cost(base['unsettleable']), transform=np.exp), interval=False))
            cells['declined'].append(show(bootstrap(share(x['unsettleable'], DECLINES), share=True), 0, scale=100, interval=False))
        rows.append((c, *sum(cells.values(), [])))
    return table(rows, [f'{q}, {m}' for q in ('article cost', 'added failure (points)', 'unsettleable cost', 'declined (%)') for m in THREE])


def debate():
    """MADAM-RAG against the stopping rule."""
    d, columns = load('madam_rag'), {}
    design = {'settleable': pd.Series(50, ['role', 'rate', 'cohort']), 'unsettleable': pd.Series(25, ['role', 'rate', 'cohort'])}
    for m in THREE:
        x = {(s, v): pick(d, model=m, setting=s, version=v) for s in ('MADAM-RAG', 'stopping rule') for v in design}
        fails = lambda s: bootstrap({'settleable': (1, failure(x[s, 'settleable']))}, share=True, design=design, by_draw=False)
        cost = {v: (w, world_cost(x['MADAM-RAG', v]) - world_cost(x['stopping rule', v])) for v, w in (('settleable', 2 / 3), ('unsettleable', 1 / 3))}
        columns[m] = [show(fails('MADAM-RAG'), 1, scale=100), show(fails('stopping rule'), 1, scale=100),
                      show(bootstrap(cost, design=design, by_draw=False, transform=np.exp)),
                      show(ratio(log_premium(pick(d, model=m, setting='MADAM-RAG', source='articles'))))]
    return pd.DataFrame(columns, index=pd.Index(['settleable worlds failed, MADAM-RAG (%)', 'settleable worlds failed, stopping rule (%)',
                                                 'synthetic cost, MADAM-RAG / stopping rule', 'conflict premium on articles, MADAM-RAG'], name='row'))


# Other formats and closed models

def formats():
    d, rows = load('formats'), []
    for f in ('five passages', 'split sources', 'three values', 'two turns', 'own first reply'):
        r = []
        level = {(m, c): log_tokens(pick(d, setting=f, model=m, condition=c)) for m in THREE for c in d.condition.unique()}
        for a, b in (('unresolved', 'no sentence'), ('directive', 'no sentence'), ('source claim', 'declarative decision'), ('stopping rule', 'unresolved')):
            r += [show(ratio(level[m, a], level[m, b]), interval=False) for m in THREE]
        rows.append((f, *r))
    return table(rows, [f'{c}, {m}' for c in ('unresolved / agreeing', 'directive / agreeing', 'claim / declarative decision', 'rule / unresolved') for m in THREE])


def closed_level(d, model, run, setting, condition):
    x = pick(d, model=model, run=run, setting=setting)
    x = pick(x, version='agreeing 1') if condition == 'agreeing' else pick(x, condition=condition, version='conflicting')
    return log_tokens(x) if len(x) else None


# Contrasts for which the paper prints no interval.
POINT_ONLY = {(a, b, e, m) for a, b in (('declarative decision', 'agreeing'), ('stopping rule', 'unresolved')) for e in ('medium', 'xhigh') for m in CLOSED} - \
    {('stopping rule', 'unresolved', 'xhigh', 'Claude Sonnet 5.5')}
PRICES = {'Claude Sonnet 5.5': (2, 10), 'Claude Opus 5.5': (4, 20)}     # dollars per million input and output tokens


def closed():
    d, rows = load('closed'), []

    def add(setting, a, b, effort):
        r = []
        for m in CLOSED:
            x, y = (closed_level(d, m, effort, setting, c) for c in (a, b))
            r.append('-' if x is None or y is None else show(ratio(x, y), interval=(a, b, effort, m) not in POINT_ONLY))
        rows.append((f'{a} / {b}, {effort}' + ('' if setting == 'two passages' else f', {setting}'), *r))

    for a, b, efforts in (('unresolved', 'agreeing', ('medium', 'high', 'xhigh')), ('directive', 'agreeing', ('high',)),
                          ('declarative decision', 'agreeing', ('medium', 'high', 'xhigh')), ('permission', 'directive', ('high',)),
                          ('source claim', 'declarative decision', ('medium', 'high', 'xhigh')), ('stopping rule', 'unresolved', ('medium', 'high', 'xhigh'))):
        for effort in efforts:
            add('two passages', a, b, effort)
    for setting in ('three values', 'two turns'):
        for a, b in (('unresolved', 'agreeing'), ('directive', 'agreeing'), ('permission', 'directive')):
            add(setting, a, b, 'high')
    for c in ('agreeing', 'unresolved', 'directive', 'declarative decision'):
        r = []
        for m in CLOSED:
            x = pick(d, model=m, run='high', setting='two passages')
            x = pick(x, version='agreeing 1') if c == 'agreeing' else pick(x, condition=c, version='conflicting')
            r.append(f'{(x.prompt_tokens.mean() * PRICES[m][0] + x.completion_tokens.mean() * PRICES[m][1]) / 1000:.2f}' if m in PRICES else '-')
        rows.append((f'list price of 1,000 calls ($), {c}', *r))
    return table(rows, CLOSED)


TABLES = {
    'table_2_transfer': transfer,
    'table_4_capped': capped_notes,
    'table_5_initial_comparison': initial_comparison,
    'table_6_extension': extension,
    'table_6_factorial': factorial,
    'table_7_crossed': crossed,
    'table_7_trace_intervention': trace_intervention,
    'table_7_switches': switches,
    'table_8_known_answer': known_answer,
    'table_9_six_models': six_models,
    'table_10_repeated_value': repeated_value,
    'table_11_baselines': baselines,
    'table_12_madam_rag': debate,
    'table_13_formats': formats,
    'table_14_closed_models': closed,
}
