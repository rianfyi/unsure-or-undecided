"""Measure what a conflict costs on your own model, through any OpenAI-compatible API.

    python measure.py premium --model openai/gpt-oss-20b --url http://localhost:8000/v1
    python measure.py rule    --model openai/gpt-oss-20b --url http://localhost:8000/v1

premium  asks 47 Wikipedia questions whose two passages agree or conflict, without and with the directive.
rule     asks 750 questions on synthetic documents with known answers, without and with the stopping rule.

Each response is saved in runs/ as it arrives, so the same command continues an interrupted run.
An API key is read from OPENAI_API_KEY.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from undecided.grading import grade
from undecided.stats import load, log_premium, mean_tokens, pick, ratio
from undecided.tables import rule_against_unresolved, show

TESTS = {'premium': ('extension', {'setting': 'extension articles', 'condition': ['unresolved', 'directive'], 'wording': ['passages', 'a']}),
         'rule': ('transfer', {'condition': ['unresolved', 'stopping rule'], 'wording': ['documents', 'ET-3']})}
ABOUT = ['prompt_id', 'source', 'generator', 'unit', 'item', 'version', 'condition', 'wording', 'correct']


def questions(test):
    """The prompts of a test and what each of them is."""
    name, which = TESTS[test]
    about = pick(load(name), **which).drop_duplicates('prompt_id')[ABOUT]
    return about.merge(pd.read_parquet(f'data/prompts/{name}.parquet'), on='prompt_id', validate='1:1')


def without_brackets(text):
    """Small models copy the brackets of "ANSWER: <value>". They hold a value, so drop them on the answer line."""
    return re.sub(r'answer\s*:.*', lambda m: re.sub(r'<([^<>|/]+)>', r'\1', re.sub(r'</?value>', '', m[0])), text, flags=re.I)


def ask(q, sample, model, url, options):
    """One graded response."""
    messages = [{'role': 'system', 'content': q.system}, {'role': 'user', 'content': q.user}]
    request = urllib.request.Request(url.rstrip('/') + '/chat/completions', json.dumps({'model': model, 'messages': messages, **options}).encode(),
                                     {'Content-Type': 'application/json', 'Authorization': f"Bearer {os.environ.get('OPENAI_API_KEY', 'none')}"})
    for wait in 2, 10, 60, None:
        try:
            with urllib.request.urlopen(request, timeout=3600) as r:
                reply = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if wait is None or (e.code != 429 and e.code < 500):
                raise RuntimeError(f'{url} answered {e.code}: {e.read().decode()[:500]}') from None
        except OSError:
            if wait is None:
                raise
        time.sleep(wait)
    choice, text = reply['choices'][0], reply['choices'][0]['message'].get('content') or ''
    answer, outcome = grade(without_brackets(text), q.value_a, q.value_b, q.source, reasoning=False)
    return {'prompt_id': q.prompt_id, 'sample': sample, 'outcome': outcome, 'answer': answer, 'capped': choice['finish_reason'] == 'length',
            'completion_tokens': reply['usage']['completion_tokens'], 'text': text, 'options': options}


def collect(todo, path, workers, **api):
    """Ask what is not in the file yet, and add each response to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.open()] if path.exists() else []
    if any(r['options'] != api['options'] for r in rows):
        raise SystemExit(f'{path} holds responses with other options. Move it away to start again.')
    done = {(r['prompt_id'], r['sample']) for r in rows}
    todo = [(q, s) for q, s in todo if (q.prompt_id, s) not in done]
    with path.open('a') as f, ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(ask, q, s, **api) for q, s in todo]
        try:
            for n, job in enumerate(as_completed(jobs), 1):
                f.write(json.dumps(job.result()) + '\n')
                f.flush()
                print(f'\r{n:,} of {len(jobs):,} responses', end='' if n < len(jobs) else '\n', flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def premium(d):
    """Mean tokens per call, and the conflict premium with its 95% interval."""
    rows = {}
    for c in 'unresolved', 'directive':
        x = pick(d, condition=c)
        conflict = x.version == 'conflicting'
        rows[c] = [f'{x[~conflict].completion_tokens.mean():,.0f}', f'{x[conflict].completion_tokens.mean():,.0f}', show(ratio(log_premium(x)))]
    return pd.DataFrame(rows.values(), index=rows, columns=['tokens, agreeing', 'tokens, conflicting', 'premium'])


def where_it_pays(d):
    """The shares of open conflicts at which the stopping rule costs fewer tokens on average."""
    extra, saved = (sign * (mean_tokens(pick(d, condition='stopping rule', wording='ET-3', version=v)) - mean_tokens(pick(d, condition='unresolved', version=v)))
                    for sign, v in ((1, 'settleable'), (-1, 'unsettleable')))
    if extra * saved > 0:
        return f"{'above' if extra > 0 else 'below'} {100 * extra / (extra + saved):.1f}%"
    return 'every share' if saved > 0 or extra < 0 else 'none'


def rule(d):
    """The stopping rule against no rule, on conflicts that the other documents settle or leave open."""
    e = rule_against_unresolved(d)
    return pd.Series({'cost on open conflicts, times unresolved': show(e['cost_unsettleable']),
                      'cost on settleable conflicts, times unresolved': show(e['cost_settleable']),
                      'open conflicts answered CONFLICT (%)': show(e['conflict'], 1, scale=100),
                      'settleable pairs failed without the rule (%)': show(e['failed_without'], 1, scale=100),
                      'settleable pairs failed with the rule (%)': show(e['failed_with'], 1, scale=100),
                      'share of open conflicts at which the rule costs less': where_it_pays(d)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('test', choices=TESTS)
    parser.add_argument('--model', required=True)
    parser.add_argument('--url', default='http://localhost:8000/v1')
    parser.add_argument('--samples', type=int, default=1, help='responses per prompt')
    parser.add_argument('--workers', type=int, default=32, help='calls at the same time')
    parser.add_argument('--options', type=json.loads, default={}, help='''more fields for each request, such as '{"reasoning_effort": "high"}' ''')
    args = parser.parse_args()
    q = questions(args.test)
    path = Path('runs', args.model.replace('/', '--'), f'{args.test}.jsonl')
    collect([(r, s) for s in range(args.samples) for r in q.itertuples()], path, args.workers, model=args.model, url=args.url, options=args.options)
    d = pd.read_json(path, lines=True, dtype={'answer': str}).merge(q, on='prompt_id', validate='m:1')
    print(f"\n{(premium if args.test == 'premium' else rule)(d).to_string()}\n\n{len(d):,} responses in {path}, {d.capped.sum():,} of them cut off by the token cap")
