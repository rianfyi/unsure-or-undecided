"""Numbers that the paper gives in running text and that no table prints."""
import numpy as np
import pandas as pd
from scipy import stats

from .stats import bootstrap, break_even, correct, failure, load, log_premium, log_tokens, mean_tokens, pick, ratio, share, world_cost
from .tables import (DECLINES, G20, K2, OLMO7, QWEN, THREE, crossed_premiums, extension_premiums, initial_premiums,
                     removed, sentence, show, switch_gain)

BF16 = 'Qwen3.8-27B-bf16'
from .worlds import surface_auc


def spread(values, digits=1):
    """'from low to high'."""
    values = list(values)
    return f'{min(values):.{digits}f} to {max(values):.{digits}f}'


def simultaneous(x, family):
    """Bonferroni interval for one of a family of ratios."""
    half = stats.t.ppf(1 - .025 / family, len(x) - 1) * x.std() / len(x) ** .5
    return np.exp(x.mean() - half), np.exp(x.mean() + half)


def worlds():
    """The surface check on the 300 settleable and 150 + 150 unsettleable worlds."""
    d = pd.concat([pick(load(n), condition='unresolved', version=['settleable', 'unsettleable'], model=QWEN) for n in ('known_answer', 'transfer')])
    p = pd.concat([pd.read_parquet(f'data/prompts/{n}.parquet') for n in ('known_answer', 'transfer')])
    d = d.merge(p[['prompt_id', 'user']], on='prompt_id').drop_duplicates('user')
    auc = [surface_auc(x.user, x.unit, x.version == 'unsettleable') for _, x in d.groupby('generator')]
    yield 'surface classifier, AUC', spread(auc, 2)


def initial():
    d, p = load('initial'), initial_premiums()
    main = pick(d, run='main', setting=['notes', 'articles'])
    u = {k[:2]: v for k, v in p.items() if k[2:] == ('main', 'unresolved')}
    yield 'unresolved premium, without K2 on notes', spread(ratio(v)[0] for k, v in u.items() if k != ('notes', K2))
    yield 'lowest simultaneous lower bound of the 12 unresolved premiums', f'{min(simultaneous(v, 12)[0] for v in u.values()):.2f}'
    yield 'articles whose conflicting version costs more, fewest of 23', min(int((v > 0).sum()) for k, v in u.items() if k[0] == 'articles')
    unresolved = pick(main, condition='unresolved')
    yield 'answer-token premium, unresolved', spread((ratio(log_premium(x, 'answer_tokens'))[0] for _, x in unresolved.groupby(['setting', 'model'])), 2)
    known = pick(load('known_answer'), run='', version=['settleable', 'unsettleable'], model=[QWEN, G20, OLMO7])
    both = pd.concat([pick(main, version='conflicting'), known])
    shares = (both.reasoning_tokens / both.completion_tokens).astype(float).groupby([both.source, both.version, both.model, both.condition, both.wording]).mean()
    yield 'reasoning share of completion tokens on conflicting items (%), by sentence', spread(100 * shares)
    baker = pick(main, model=QWEN, unit='Q064', condition='directive', version=['agreeing 1', 'agreeing 2'])
    yield 'Marina Baker article, agreeing passages under the directive, tokens', round(baker.completion_tokens.mean())
    k2 = pick(main, model=K2, setting='notes')
    for c in ('unresolved', 'directive'):
        x = pick(k2, condition=c, version='conflicting')
        yield f'K2 notes, {c}: capped of {len(x)}', int(x.capped.sum())
    x = pick(k2, condition='unresolved', version='conflicting', capped=True)
    yield 'K2 notes, unresolved: capped responses that loop', int(x.looping.astype(bool).sum())
    still = k2[~k2.looping.astype(bool)]
    mean = still.groupby(['condition', 'version']).completion_tokens.mean()
    for c in ('unresolved', 'directive', 'stated rule'):
        controls = still[(still.condition == c) & still.version.str.startswith('agreeing')].completion_tokens.mean()
        yield f'K2 notes, {c}: ratio of mean tokens without loops', f"{mean[c, 'conflicting'] / controls:.1f}"


def decision():
    p, x = extension_premiums(), crossed_premiums()
    models = sorted({k[0] for k in p})
    first = {m: p[m, 'unresolved', 'p'] for m in models}
    for c in ('directive', 'stated rule'):
        yield f'extension, premium removed by the {c} (%)', spread((100 * removed(p[m, c, w], first[m]) for m in models for w in 'ab'), 0)
    both = [simultaneous(p[m, 'directive', w] - p[m, 'stated rule', w], 8) for m in models for w in 'ab']
    yield 'extension, directive / stated rule, simultaneous intervals that exclude 1, of 8', sum(high < 1 or low > 1 for low, high in both)
    yield 'extension, premium ratio cut by command against permission (%)', spread((100 - 100 / ratio(p[m, 'permission', w], p[m, 'command', w])[0] for m in models for w in 'ab'), 0)
    yield 'extension, Olmo-3-7B-Think, permission / source claim, a and b', ' and '.join(show(ratio(p[OLMO7, 'permission', w], p[OLMO7, 'source claim', w]), interval=False) for w in 'ab')
    yield 'crossed test, premium removed by the neutral clause (%)', spread((100 * removed(x[m, 'neutral clause'], x[m, 'no sentence']) for m in THREE), 0)
    f = pick(load('factorial'), run='main', condition=['declarative decision', 'source claim'])
    follows = f.assign(yes=(f.outcome == f.named) & ~f.capped).groupby(['model', 'condition', 'wording']).yes.mean()
    yield 'factorial, answers that give the named value (%)', spread(100 * follows)
    yield 'extension, Olmo-3-7B-Think, switches per trace, unresolved - directive', show(switch_gain(OLMO7), 1)


def claim():
    """What a source claim adds, and what the reasoning is about under each sentence."""
    e, x, f = pick(load('extension'), setting='extension articles', version='conflicting'), pick(load('crossed'), version='conflicting'), load('factorial')
    part = lambda d, m, c, w: log_tokens(d[(d.model == m) & (d.condition == c) & d.wording.str.startswith(w)])
    models = sorted(e.model.unique())
    gap = {m: [ratio(part(e, m, 'directive', w), part(e, m, 'stated rule', w))[0] for w in 'ab'] for m in models}
    yield 'extension, directive / stated rule in tokens on conflicting items, Qwen', spread(gap[QWEN], 2)
    yield 'extension, the same on the other three models', spread((v for m in models if m != QWEN for v in gap[m]), 2)
    pairs = [(pick(f, run='main'), 'command'), (pick(f, run='follow-up'), 'declarative decision')]
    added = {m: [ratio(part(d, m, f'{c} with claim', w), part(d, m, c, w))[0] for d, c in pairs for w in 'ab']
             + [ratio(part(x, m, 'declarative decision with claim', 'a'), part(x, m, 'declarative decision', 'a'))[0]] for m in THREE}
    yield 'factorial and crossed test, decision with claim / decision, all', spread(sum(added.values(), []), 2)
    yield 'the same on the gpt-oss models', spread((v for m in THREE if m != QWEN for v in added[m]), 2)
    yield 'the same on Qwen', spread(added[QWEN], 2)
    first = {m: extension_premiums()[m, 'unresolved', 'p'] for m in models}
    left = {m: [100 * removed(extension_premiums()[m, 'permission', w], first[m]) for w in 'ab'] for m in models}
    yield 'extension, premium removed by permission, without Olmo-3-7B-Think (%)', spread((v for m in models if m != OLMO7 for v in left[m]), 0)
    yield 'extension, premium removed by permission, Olmo-3-7B-Think (%)', spread(left[OLMO7], 0)
    for what, hit in (('call the sentence unclear', e.unclear), ('wonder which answer is expected', e.expected > 0)):
        rate = 100 * hit.groupby([e.condition, e.model, e.wording]).mean()
        for c in ('unresolved', 'permission', 'directive', 'source claim', 'stated rule'):
            for m in models:
                yield f'extension, {c}, {m}, traces that {what} (%)', spread(rate[c, m], 0)
    total = e.groupby(['condition', 'model', 'wording'])[['words', 'instruction_words', 'expected']].sum()
    for c in ('unresolved', 'permission', 'directive'):
        for m in models:
            yield f'extension, {c}, {m}, sentences per 1,000 words that wonder which answer is expected', spread((1000 * total.expected / total.words)[c, m], 2)
    for c in ('source claim', 'stated rule'):
        for m in models:
            yield f'extension, {c}, {m}, reasoning words in sentences about the instruction (%)', spread((100 * total.instruction_words / total.words)[c, m], 0)
    for m in THREE:
        yield f'crossed test, decision with claim, {m}, traces that call the sentence unclear (%)', f"{100 * pick(x, model=m, condition='declarative decision with claim').unclear.mean():.0f}"
    # The example in the appendix: the median article by source claim / decision, and in each condition the fourth of eight responses by tokens
    g = pick(x, model=G20)
    order = (part(g, G20, 'source claim', 'a') - part(g, G20, 'declarative decision', 'a')).sort_values()
    unit = order.index[len(order) // 2]
    yield 'example traces, median article and its source claim / decision', f'{unit}, {np.exp(order[unit]):.2f}'
    for c in ('no sentence', 'declarative decision', 'source claim'):
        r = pick(g, unit=unit, condition=c).sort_values('completion_tokens').iloc[3]
        yield f'example traces, {c}, response and tokens', f'{r.response_id}, {r.completion_tokens}'


def quantization():
    """Qwen3.8-27B in INT4 against bf16, and the stopping rule if INT4 inflates the cost of open conflicts as much as on the articles."""
    p, d = initial_premiums(), pick(load('transfer'), model=QWEN, run='')
    for s in ('notes', 'articles'):
        yield f'{s}, unresolved premium, INT4 / bf16', show(ratio(p[s, QWEN, 'main', 'unresolved'], p[s, BF16, 'main', 'unresolved']))
    inflation = ratio(p['articles', QWEN, 'main', 'unresolved'], p['articles', BF16, 'main', 'unresolved'])[0]
    x = {(c, v): sentence(d, c, w, version=v) for c, w in (('stopping rule', 'ET-3'), ('unresolved', 'documents')) for v in ('settleable', 'unsettleable')}
    cost = bootstrap(world_cost(x['stopping rule', 'unsettleable']) - world_cost(x['unresolved', 'unsettleable']), transform=np.exp)[0]
    tokens = {k: mean_tokens(v) for k, v in x.items()}
    yield 'rule / unresolved on unsettleable items, without the inflation', f'{cost * inflation:.2f}'
    even = break_even(tokens['stopping rule', 'settleable'], tokens['unresolved', 'settleable'], tokens['stopping rule', 'unsettleable'], tokens['unresolved', 'unsettleable'] / inflation)
    yield 'break-even share without the inflation (%)', f'{100 * even:.1f}'


def abstention():
    """The stopping rule against the abstention prompt on the transfer items."""
    d, b = pick(load('transfer'), run=''), pick(load('baselines'), setting='worlds', condition='abstention prompt')
    for m in THREE:
        r, a = ({v: x[x.version == v] for v in ('settleable', 'unsettleable')} for x in (sentence(d, 'stopping rule', 'ET-3', model=m), pick(b, model=m)))
        fails = bootstrap(failure(r['settleable']) - failure(a['settleable']))
        declines = bootstrap(share(r['unsettleable'], DECLINES) - share(a['unsettleable'], DECLINES))
        yield f'{m}, pair failure, rule - abstention prompt (points)', show(fails, 1, scale=100)
        yield f'{m}, unsettleable items declined, rule - abstention prompt (points)', show(declines, 1, scale=100)
        yield f'{m}, unsettleable share above which the rule is more accurate than the abstention prompt (%)', f'{100 * max(fails[0], 0) / (max(fails[0], 0) + declines[0]):.1f}'
        yield f'{m}, unsettleable share above which the rule costs less than the abstention prompt (%)', f"{100 * break_even(*(mean_tokens(x[v]) for v in ('settleable', 'unsettleable') for x in (r, a))):.1f}"


def rule():
    d = load('transfer')
    x = {c: sentence(d, c, w, model=G20, version='settleable', run='') for c, w in (('stopping rule', 'ET-3'), ('unresolved', 'documents'))}
    wrong = {c: v[~correct(v)] for c, v in x.items()}
    yield 'gpt-oss-20b, settleable responses failed by the rule', len(wrong['stopping rule'])
    yield 'of these, CONFLICT', int((wrong['stopping rule'].outcome == 'conflict').sum())
    for c in x:
        yield f'gpt-oss-20b, settleable responses with the wrong value, {c}', int(wrong[c].outcome.isin(['A', 'B', 'other']).sum())
    for m in THREE:
        t = {(c, v): sentence(d, c, w, model=m, version=v, run='') for c, w in (('stopping rule', 'ET-3'), ('unresolved', 'documents')) for v in ('settleable', 'unsettleable')}
        added = bootstrap(failure(t['stopping rule', 'settleable']) - failure(t['unresolved', 'settleable']))[0]
        gained = bootstrap(share(t['stopping rule', 'unsettleable'], ['conflict']), share=True)[0]
        yield f'{m}, unsettleable share above which the rule is more accurate (%)', f'{100 * added / (added + gained):.1f}'
    extra = [mean_tokens(sentence(d, 'stopping rule', 'ET-3', model=m, version='settleable')) - mean_tokens(sentence(d, 'unresolved', model=m, version='settleable', run='')) for m in THREE]
    yield 'tokens the rule adds per settleable item', spread(extra, 0)
    base = [mean_tokens(sentence(d, 'unresolved', model=m, version='settleable', run='')) for m in THREE]
    yield 'mean tokens the rule adds per settleable item, Qwen, gpt-oss-20b and gpt-oss-120b (%)', ', '.join(f'{100 * a / b:.0f}' for a, b in zip(extra, base))
    no = pick(d, model=OLMO7, condition='check step', check='no', capped=False)
    yield 'Olmo-3-7B-Think, CHECK: no lines followed by a value (%)', f"{100 * no.outcome.isin(['A', 'B']).mean():.0f}"
    # Without labels: the CONFLICT share at the break-even point, and the cost on the 47 unlabeled articles
    a = load('baselines')
    for m in THREE:
        t = {(c, v): sentence(d, c, w, model=m, version=v, run='', capped=False) for c, w in (('stopping rule', 'ET-3'), ('unresolved', 'documents')) for v in ('settleable', 'unsettleable')}
        extra, saved = (s * (mean_tokens(t['stopping rule', v]) - mean_tokens(t['unresolved', v])) for v, s in (('settleable', 1), ('unsettleable', -1)))
        p = extra / (extra + saved)
        rate = {v: bootstrap(share(t['stopping rule', v], ['conflict']), share=True)[0] for v in ('settleable', 'unsettleable')}
        yield f'{m}, CONFLICT share at the break-even point (%)', f"{100 * (p * rate['unsettleable'] + (1 - p) * rate['settleable']):.1f}"
        level = {c: log_tokens(pick(a, setting='articles', model=m, condition=c)) for c in ('stopping rule', 'unresolved')}
        yield f'{m}, rule / unresolved on the articles', show(ratio(level['stopping rule'], level['unresolved']), interval=False)


def repeats():
    d = pick(load('repeated_value'), run='with abstention prompt', setting='third document', version='unsettleable')
    mean = lambda x, hit: 100 * float(hit.groupby([x.generator, x.unit]).mean().groupby('generator').mean().mean())
    u = [pick(d, model=m, condition='unresolved') for m in THREE]
    yield 'unresolved, answers that give the repeated value (%)', spread((mean(x, x.outcome == x.repeated) for x in u), 0)
    for c in ('abstention prompt', 'stopping rule'):
        yield f'{c}, declined (%)', spread((mean(x, x.outcome.isin(DECLINES)) for x in (pick(d, model=m, condition=c) for m in THREE)), 0)
    s = pick(load('formats'), setting='split sources')
    for c, hit in (('unresolved', lambda x: x.outcome == x.repeated), ('directive', lambda x: x.outcome == x.named), ('stopping rule', lambda x: x.outcome == 'conflict')):
        name = {'unresolved': 'the repeated value', 'directive': 'the named value', 'stopping rule': 'CONFLICT'}[c]
        yield f'split sources, {c}, answers {name} (%)', spread((100 * hit(x).mean() for x in (pick(s, model=m, condition=c, capped=False) for m in THREE)), 0)


def vote(agree=4):
    """Five unresolved samples answer a value only if at least four of them give it."""
    d, new = load('vote'), pick(load('transfer'), model=G20, run='')
    d = pick(d, version='unsettleable')
    votes = pick(d, capped=False).groupby(['generator', 'unit']).outcome.agg(lambda o: o[o.isin(['A', 'B'])].value_counts().max() if o.isin(['A', 'B']).any() else 0)
    rule = sentence(new, 'stopping rule', 'ET-3', version='unsettleable')
    catches = (votes < agree).astype(float)
    yield 'vote, unsettleable conflicts caught (%)', show(bootstrap(catches, share=True, seed=563001), 1, scale=100)
    yield 'stopping rule, unsettleable conflicts caught (%)', show(bootstrap(share(rule, ['conflict']), share=True, seed=563001), 1, scale=100)
    total = np.log(d.groupby(['generator', 'unit']).completion_tokens.sum().astype(float))
    yield 'vote / rule, cost', show(bootstrap(total - world_cost(rule), transform=np.exp, seed=563001))


def context():
    """Claude Sonnet 5.5 with 10, 20 or 40 added excerpts."""
    d, premium, left = load('closed'), [], []
    for n in (10, 20, 40):
        level = {c: log_tokens(pick(d, setting=f'{n} excerpts', condition=c)) for c in ('no sentence', 'unresolved', 'directive')}
        premium.append(level['unresolved'] - level['no sentence'])
        left.append(level['directive'] - level['no sentence'])
    yield 'added excerpts, unresolved / agreeing at 10, 20 and 40', ', '.join(show(ratio(x), interval=False) for x in premium)
    yield 'added excerpts, directive / agreeing', spread((ratio(x)[0] for x in left), 2)
    yield 'added excerpts, premium removed by the directive (%)', spread((100 * removed(a, b) for a, b in zip(left, premium)), 0)


def text_numbers():
    rows = [(f.__name__, *r) for f in (worlds, initial, decision, claim, rule, abstention, quantization, repeats, vote, context) for r in f()]
    return pd.DataFrame(rows, columns=['part', 'quantity', 'value']).set_index('part')
