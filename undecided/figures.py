"""One function per figure of the paper. Each returns the plotted numbers, which draw_figures.py turns into TikZ."""
import numpy as np
import pandas as pd

from .stats import GENERATORS, load, log_premium, pick, ratio
from .tables import (INITIAL, OLMO7, QWEN, THREE, crossed_premiums, extension_premiums, initial_premiums, known_answer_estimates,
                     trace_ratio)


def frame(rows, keys):
    """rows of (key, ..., (value, low, high))."""
    return pd.DataFrame([(*r[:-1], *r[-1]) for r in rows], columns=[*keys, 'value', 'low', 'high'])


def figure_1():
    """One article on Qwen3.8-27B INT4: mean completion tokens over 16 samples."""
    d = pick(load('initial'), setting='articles', run='main', model=QWEN, unit='Q064')
    mean = lambda c, versions: pick(d, condition=c, version=versions).completion_tokens.mean()
    return pd.DataFrame([('agreeing', mean('unresolved', ['agreeing 1', 'agreeing 2'])), ('conflicting', mean('unresolved', ['conflicting'])),
                         ('conflicting, directive', mean('directive', ['conflicting']))], columns=['input', 'tokens'])


def figure_2():
    """Share of responses to conflicting notes that are still reasoning after t tokens, and the premiums."""
    d = pick(load('initial'), setting='notes', version='conflicting')
    curves = []
    for m in INITIAL:
        x = pick(d, model=m)
        tokens = {c: pick(x, run=r, condition=c).reasoning_tokens.to_numpy(dtype=int) for c, r in (('unresolved', 'main'), ('directive', 'main'), ('permission', 'permission'))}
        last = max(v.max() for v in tokens.values() if len(v))
        for t in np.exp(np.linspace(np.log(16), np.log(last), 60)).round().astype(int):
            curves += [(m, c, t, (tokens[c] >= t).mean()) for c in ('unresolved', 'directive')]
    return pd.DataFrame(curves, columns=['model', 'condition', 'tokens', 'share'])


def figure_2_premiums():
    p = initial_premiums()
    return frame([(m, s, c, ratio(p[s, m, 'main', c])) for m in INITIAL for s in ('notes', 'articles') for c in ('unresolved', 'directive')], ['model', 'source', 'condition'])


def figure_3():
    """Premium or cost under a decision and under a source claim, relative to the control sentence of each test."""
    p, x, t, rows = extension_premiums(), crossed_premiums(), pick(load('trace_intervention'), setting='cut at the second value'), []
    for m in THREE + [OLMO7]:
        for c, name in (('command', 'decision'), ('source claim', 'claim')):
            rows += [('a', m, f'{name} {w}', ratio(p[m, c, w], p[m, 'permission', w])) for w in 'ab']
    for m in THREE:
        rows += [('b', m, name, ratio(x[m, c], x[m, 'neutral clause'])) for c, name in (('declarative decision', 'decision'), ('source claim', 'claim'))]
        rows += [('c', m, name, trace_ratio(pick(t, model=m), c, 'neutral sentence')) for c, name in (('decision', 'decision'), ('source claim', 'claim'))]
    return frame(rows, ['panel', 'model', 'sentence'])


def figure_4():
    """Settleable pairs answered correctly, and tokens on unsettleable items relative to unresolved."""
    rows = []
    for (m, c, w), q in known_answer_estimates().items():
        name = f'{c}, {w}' if c == 'stopping rule' else c
        value, low, high = q['failed']
        rows += [(m, name, 'cost', q['cost']), (m, name, 'correct', (1 - value, 1 - high, 1 - low))]
    return frame(rows, ['model', 'condition', 'measure'])


def figure_5():
    """Tokens per item by the share of conflicts that are unsettleable, with bootstrap bands over worlds."""
    d, rows = pick(load('transfer'), run=''), []
    for m in THREE:
        rng = np.random.default_rng(3500)
        for c, w in (('unresolved', 'documents'), ('stopping rule', 'ET-3')):
            world = {v: pick(d, model=m, condition=c, wording=w, version=v).groupby(['generator', 'unit']).completion_tokens.mean().astype(float) for v in ('settleable', 'unsettleable')}
            point = {v: x.groupby('generator').mean().mean() for v, x in world.items()}
            sample = {v: np.mean([rng.choice(x.loc[g].to_numpy(), size=(10_000, len(x.loc[g]))).mean(axis=1) for g in GENERATORS], axis=0) for v, x in world.items()}
            for p in np.arange(0, 55, 5) / 100:
                mix = lambda q: (1 - p) * q['settleable'] + p * q['unsettleable']
                rows.append((m, c, round(100 * p), (mix(point), *np.quantile(mix(sample), [.025, .975]))))
    return frame(rows, ['model', 'condition', 'unsettleable share (%)'])


def figure_6():
    """Reasoning-token and answer-token premiums under the unresolved sentence."""
    d, rows = pick(load('initial'), run='main', condition='unresolved'), []
    for s in ('notes', 'articles'):
        for m in INITIAL:
            rows += [(s, m, part, ratio(log_premium(pick(d, setting=s, model=m), f'{part}_tokens'))) for part in ('reasoning', 'answer')]
    return frame(rows, ['source', 'model', 'tokens'])


FIGURES = {f.__name__: f for f in (figure_1, figure_2, figure_2_premiums, figure_3, figure_4, figure_5, figure_6)}
