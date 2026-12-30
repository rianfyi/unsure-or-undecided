"""Estimators. An estimate is a tuple (value, low, high) with a 95% interval."""
import functools

import numpy as np
import pandas as pd
from scipy import stats

GENERATORS = ['role', 'rate', 'cohort']


def load(name, folder='data/responses'):
    d = pd.read_parquet(f'{folder}/{name}.parquet')
    for c in d.columns[d.dtypes == 'category']:
        d[c] = d[c].astype(str)
    return d


def pick(d, **where):
    """Rows whose columns equal the given values. A list matches any of its values."""
    for column, value in where.items():
        d = d[d[column].isin(value) if isinstance(value, list) else d[column] == value]
    return d


# Articles and notes: paired by article or note, with t intervals on the log scale.

def log_tokens(d, column='completion_tokens'):
    """Log of the mean tokens of each article or note."""
    return np.log(d.groupby('unit')[column].mean().astype(float).clip(lower=1))


def log_premium(d, column='completion_tokens'):
    """Log ratio of conflicting tokens to the mean of the agreeing controls, for each article or note."""
    mean = d.groupby(['unit', 'version'])[column].mean().astype(float).clip(lower=1).unstack()
    return np.log(mean['conflicting']) - np.log(mean.filter(like='agreeing').mean(axis=1))


def t_interval(x, transform=np.exp):
    x = np.asarray(x, dtype=float)
    assert np.isfinite(x).all()
    half = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return tuple(float(transform(v)) for v in (x.mean(), x.mean() - half, x.mean() + half))


def ratio(a, b=0):
    """Geometric-mean ratio exp(a - b) over the articles or notes that both have."""
    return t_interval((a - b).dropna())


# Synthetic worlds: a bootstrap over worlds within each generator. Generators have equal weight.

@functools.lru_cache(maxsize=None)
def draws(sizes, by_draw=True, seed=3500, n_draws=10_000):
    """Resampled indices for each group in sizes, a tuple of (group, size)."""
    rng = np.random.default_rng(seed)
    if not by_draw:
        return {g: rng.integers(0, n, size=(n_draws, n)) for g, n in sizes}
    out = {g: np.empty((n_draws, n), dtype=np.int64) for g, n in sizes}
    for i in range(n_draws):
        for g, n in sizes:
            out[g][i] = rng.integers(0, n, size=n)
    return out


def bootstrap(values, share=False, design=None, by_draw=True, transform=None, seed=3500):
    """Mean over generators of a value per world.

    values is a Series indexed by (generator, unit), or a dict {version: (weight, Series)} for a mix of versions.
    Shares get percentile intervals and contrasts get basic intervals. design lists the versions drawn together,
    so that estimates from the same experiment use the same resamples.
    """
    if not isinstance(values, dict):
        values = {None: (1, values)}
    design = design or {v: s.groupby('generator').size() for v, (_, s) in values.items()}
    sizes = tuple(((g, v), int(n[g])) for g in GENERATORS for v, n in design.items() if g in n.index)
    index = draws(sizes, by_draw, seed)
    point, sample = 0, 0
    for v, (weight, s) in values.items():
        used = [g for g in GENERATORS if g in s.index.get_level_values('generator')]
        for g in used:
            x = s.loc[g].sort_index().to_numpy(dtype=float)
            point = point + weight * x.mean() / len(used)
            sample = sample + weight * x[index[g, v]].mean(axis=1) / len(used)
    low, high = np.quantile(sample, [.025, .975])
    if not share:
        low, high = 2 * point - high, 2 * point - low
    return tuple(float(transform(v)) if transform else float(v) for v in (point, low, high))


def world_cost(d, column='completion_tokens'):
    """Mean log tokens of each world."""
    return np.log(d[column].astype(float).clip(lower=1)).groupby([d.generator, d.unit]).mean()


def correct(d):
    return (d.outcome == d.correct) & ~d.capped


def failure(d):
    """Share of samples in which a world's pair fails, that is, either twin is wrong or capped."""
    return 1 - correct(d).groupby([d.generator, d.unit, d['sample']]).all().groupby(level=[0, 1]).mean()


def share(d, outcomes):
    """Share of a world's uncapped responses with one of the outcomes."""
    return (d.outcome.isin(outcomes) & ~d.capped).groupby([d.generator, d.unit]).mean()


def break_even(rule_settleable, base_settleable, rule_unsettleable, base_unsettleable):
    """Share of unsettleable conflicts above which the rule costs less, from mean tokens."""
    extra, saved = rule_settleable - base_settleable, base_unsettleable - rule_unsettleable
    return extra / (extra + saved)


def mean_tokens(d):
    """Mean tokens with equal weight on each generator."""
    return float(d.completion_tokens.astype(float).groupby(d.generator).mean().mean())
