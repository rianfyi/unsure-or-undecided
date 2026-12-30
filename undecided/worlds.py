"""Solve a synthetic world from the text of its documents, without its label.

In each world two documents answer the question directly and disagree. The solver ignores both and returns every
answer that the other documents allow: one answer for a settleable world, several for an unsettleable one.
"""
import re

import pandas as pd


def split(user):
    """(documents, question) of a world's user message."""
    body, question = user.rsplit('Question:', 1)
    return [t.strip() for t in re.split(r'Document \d+\.\n', body) if t.strip()], question.strip()


def role(docs, question):
    """Event -> session code and possible days -> post -> whoever holds the post on one of those days."""
    event = re.search(r'opening session of (.+?)\?', question)[1]
    text = '\n'.join(docs)
    code, first, last = re.search(rf'{re.escape(event)} was held at .*?\(code (\w+)\) .*?from (\d+) through (\d+)', text).groups()
    post = re.search(rf'Session {code}: presiding officer \u2014 the holder of post (\w+)', text)[1]
    terms = re.search(rf'Post {post}: (.*?)(?:\. |\.$)', text, re.M)[1]
    days = range(int(first), int(last) + 1)
    return {name for name, start, end in re.findall(r'([A-Z]\w+ [A-Z]\w+) from (\d+) \w+ to (\d+) \w+', terms)
            if any(int(start) <= day <= int(end) for day in days)}


def rate(docs, question):
    """Dispatch day + possible delays -> the old or the new rate on the inspection day."""
    account = re.search(r'account (\w+)', question)[1]
    text = '\n'.join(docs)
    old, new, batch = re.search(rf'account {account} changing the rate from (\d+) to (\d+) .*?dispatch batch (\d+)', text).groups()
    dispatched = int(re.search(rf'batch {batch} left on day (\d+)', text)[1])
    inspected = int(re.search(rf'account {account} was recorded on day (\d+)', text)[1])
    low, high = map(int, re.search(rf'Policy note for account {account}.*?takes effect (\d+) to (\d+) days after', text).groups())
    return {new if inspected >= dispatched + delay else old for delay in range(low, high + 1)}


def cohort(docs, question):
    """Total - spring list - feeder list + overlap, for the stated overlap or for every possible one."""
    cohort = re.search(r'Of the (.+?) recorded in the reserve register at (.+?), how many', question)
    animal, site = cohort[1], cohort[2]
    text = '\n'.join(docs)
    number = lambda pattern: int(re.search(pattern, text)[1])
    of = rf'of the {re.escape(animal)} recorded in the register at {re.escape(site)}, exactly (\d+) (?:is|are) on the '
    total = number(rf'exactly (\d+) {re.escape(animal)} recorded at {re.escape(site)}')
    spring, feeder = number(of + 'spring survey list'), number(of + 'north feeder list')
    codes = re.findall(rf'(\w+) covers {re.escape(animal)} at {re.escape(site)}[;.]', text)
    stated = [int(n) for c in codes for n in re.findall(rf'List cross-check {c}: of its cohort, exactly (\d+)', text)]
    overlaps = stated or range(max(0, spring + feeder - total), min(spring, feeder) + 1)
    return {str(total - spring - feeder + both) for both in overlaps}


def admissible(generator, user):
    """The answers that the documents allow, or None if a link in the chain of evidence is missing."""
    try:
        return {'role': role, 'rate': rate, 'cohort': cohort}[generator](*split(user))
    except (TypeError, AttributeError):     # a search found nothing
        return None


def surface_auc(users, worlds, unsettleable):
    """How well word and character counts tell unsettleable from settleable documents, as a cross-validated AUC.

    0.5 is chance. All versions of one world stay in the same of five folds.
    """
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import PredefinedSplit, cross_val_predict
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import MaxAbsScaler

    counts = make_union(CountVectorizer(ngram_range=(1, 2)),
                        CountVectorizer(analyzer='char', ngram_range=(3, 5)))
    model = make_pipeline(counts, MaxAbsScaler(), LogisticRegression(max_iter=2000))     # raw counts do not converge
    folds = PredefinedSplit(pd.factorize(worlds)[0] % 5)
    score = cross_val_predict(model, users, unsettleable, cv=folds, method='decision_function')
    return roc_auc_score(unsettleable, score)
