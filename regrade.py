"""Grade the full response text again and compare with data/responses/.

    python regrade.py                  every experiment
    python regrade.py transfer vote    some of them

Needs the text from the release in data/text/ (see README.md).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from undecided.grading import check_step, debate_answer, grade, grade_debate, visible
from undecided.stats import load
from undecided.traces import loops, reasoning, topics, value_switches

TEXT = Path('data/text')


def debates():
    """MADAM-RAG: the aggregator's last call holds the answer. The two other methods make one call, named final."""
    d = load('madam_rag')
    calls = pd.read_parquet(TEXT / 'madam_rag.parquet').sort_values('call')
    last = calls[calls.stage.str.endswith(('aggregate', 'final'))].groupby('response_id').text.last()
    d['text'] = d.response_id.map(last)
    outcome = []
    for r in d.itertuples():
        if r.setting == 'MADAM-RAG':
            outcome.append(grade_debate(debate_answer(visible(r.text)), r.value_a, r.value_b, r.source))
        else:
            outcome.append(grade(r.text, r.value_a, r.value_b, r.source, r.model)[1])
    return d, {'outcome': outcome}


def responses(name):
    d = load(name)
    text = pd.read_parquet(TEXT / f'{name}.parquet', columns=['response_id', 'text'])
    values = pd.read_parquet(f'data/prompts/{name}.parquet', columns=['prompt_id', 'value_a', 'value_b'])
    d = d.merge(text, on='response_id', validate='1:1').merge(values, on='prompt_id', validate='m:1')
    thinking_off = (d.condition == 'reduced reasoning') & d.model.str.startswith('Qwen')
    graded = [grade(r.text, r.value_a, r.value_b, r.source, r.model, not off) for r, off in zip(d.itertuples(), thinking_off)]
    new = {'outcome': [g[1] for g in graded], 'answer': [g[0] or '' for g in graded]}
    if 'switches' in d:
        new['switches'] = [value_switches(reasoning(r.text), r.value_a, r.value_b) if pd.notna(r.switches) else pd.NA for r in d.itertuples()]
    if 'instruction_words' in d:
        found = [topics(reasoning(t)) for t in d.text]
        new.update({c: [f[c] for f in found] for c in found[0]})
    if 'looping' in d:
        new['looping'] = [r.completion_tokens > 4000 and loops(r.text) if isinstance(r.looping, bool) else r.looping for r in d.itertuples()]
    if 'check' in d:
        new['check'] = [check_step(r.text) if r.condition == 'check step' else None for r in d.itertuples()]
    return d, new


def compare(name):
    d, new = debates() if name == 'madam_rag' else responses(name)
    different = {c: int((d[c].astype('string').fillna('') != pd.Series(v, index=d.index).astype('string').fillna('')).sum()) for c, v in new.items()}
    return name, len(d), different


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(p.stem for p in TEXT.glob('*.parquet'))
    if not names:
        sys.exit(f'{TEXT}/ is empty. README.md says how to download the response text.')
    bad = 0
    with ProcessPoolExecutor(4) as pool:
        for name, n, different in pool.map(compare, names):
            print(f'{name}: {n:,} responses,', ', '.join(f'{k} {v} different' for k, v in different.items()), flush=True)
            bad += sum(different.values())
    sys.exit(bool(bad))
