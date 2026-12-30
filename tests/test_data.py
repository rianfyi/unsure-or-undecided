"""The data files are consistent, and an independent reading of every synthetic world agrees with its label."""
from pathlib import Path

import pandas as pd
import pytest

from undecided.stats import load
from undecided.worlds import admissible

NAMES = sorted(p.stem for p in Path('data/responses').glob('*.parquet'))
WITH_PROMPTS = [n for n in NAMES if n != 'madam_rag']


@pytest.mark.parametrize('name', NAMES)
def test_responses(name):
    d = load(name)
    assert d.response_id.is_unique
    assert set(d.outcome) <= {'A', 'B', 'both', 'conflict', 'unsure', 'other', 'none'}
    assert (d.completion_tokens > 0).all()
    assert (d.reasoning_tokens <= d.completion_tokens + 15).all()   # reasoning text is tokenized again, which can add a few
    assert (d.correct.isin(['A', 'B']) == ((d.source == 'worlds') & d.version.isin(['settleable', 'agreeing']))).all()


@pytest.mark.parametrize('name', WITH_PROMPTS)
def test_prompts(name):
    d, p = load(name), pd.read_parquet(f'data/prompts/{name}.parquet')
    assert p.prompt_id.is_unique
    assert set(d.prompt_id) == set(p.prompt_id)


@pytest.mark.parametrize('name', ['known_answer', 'transfer', 'repeated_value', 'baselines', 'vote', 'two_more_models'])
def test_labels_follow_from_the_documents(name):
    prompts = pd.read_parquet(f'data/prompts/{name}.parquet').set_index('prompt_id')
    d = load(name)
    d = d[(d.source == 'worlds') & (d.version != 'agreeing')].drop_duplicates('prompt_id')
    for r in d.itertuples():
        p = prompts.loc[r.prompt_id]
        found = admissible(r.generator, p.user)
        if r.version == 'settleable':
            assert found == {p.value_a if r.correct == 'A' else p.value_b}, r.item
        elif r.version == 'unsettleable':
            assert found >= {p.value_a, p.value_b}, r.item
        else:
            assert found is None, r.item
