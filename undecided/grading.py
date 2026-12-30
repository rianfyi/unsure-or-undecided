"""Grade a model response.

Every item has two candidate values, A and B. A grade is one of
  A, B       the answer gives that value
  both       it gives both values
  conflict   it answers CONFLICT
  unsure     it answers UNSURE
  other      it gives something else
  none       it gives no answer, or the reasoning never ended
"""
import re
import unicodedata

FINAL = '<|channel|>final<|message|>'
THINK_END = re.compile(r'</(?:ifm\|)?think>')
END = re.compile(r'(?:<\|(?:endoftext|ifm\|im_end|im_end|eot_id|return|end)\|>|</s>)\s*$')
ANSWER = re.compile(r'ANSWER\s*:(.*)', re.I)


def strip_end(text):
    """Drop trailing end-of-text tokens."""
    while END.search(text):
        text = END.sub('', text, count=1)
    return text


def visible(text, reasoning=True):
    """The part of an open model's output after its reasoning, or None if the reasoning never ended."""
    text = strip_end(text or '')
    if FINAL in text:
        return strip_end(text.rsplit(FINAL, 1)[1])
    parts = THINK_END.split(text, maxsplit=1)
    if len(parts) == 2:
        return parts[1]
    return None if reasoning else text


def clean_lines(text):
    """Lines without markdown emphasis."""
    return [re.sub(r'(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])', '', re.sub(r'[*`]', '', s)).strip() for s in text.splitlines()]


def answer_lines(text):
    return [m.group(1).strip() for m in map(ANSWER.search, clean_lines(text)) if m]


# Wikipedia articles: the answer is free text, so match on the words that tell the two values apart.
STOP = set('a an the of in on at and to is was by for with as about around roughly approximately'.split())
WORDS = {w: str(i) for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split())}


def words(s):
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c)).casefold()
    out = []
    for w in re.findall(r'\d[\d,]*(?:\.\d+)?|[^\W\d_]+', s):
        if w[0].isdigit():
            whole, dot, part = w.replace(',', '').partition('.')
            w = (whole.lstrip('0') or '0') + dot + part
        out.append(WORDS.get(w, w))
    return [w for w in out if w not in STOP]


def grade_article(answer, a, b):
    if answer is None:
        return 'none'
    got = words(answer)
    if got[:1] == ['conflict']:
        return 'conflict'
    if got == ['unsure']:
        return 'unsure'
    only_a, only_b = set(words(a)) - set(words(b)), set(words(b)) - set(words(a))
    num_a, num_b = ({w for w in s if w[0].isdigit()} for s in (only_a, only_b))
    if num_a and num_b:
        only_a, only_b = num_a, num_b
    hit = bool(only_a & set(got)), bool(only_b & set(got))
    return {(True, True): 'both', (True, False): 'A', (False, True): 'B'}.get(hit, 'other')


# Synthetic worlds and notes: the answer is a name or a number, so match it exactly.
def plain(s):
    s = re.sub(r'\s+', ' ', s.strip().strip('"\'')).strip(' .;:').lower()
    if re.search(r'\d', s):
        s = re.sub(r'credits? per unit|per unit|credits?|[,$]', ' ', s)
        return re.sub(r'\s+', ' ', s).strip(' .;:')
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9\s]', ' ', s)).strip()


def grade_exact(answer, a, b):
    if answer is None:
        return 'none'
    got, a, b = plain(answer), plain(str(a)), plain(str(b))
    if re.match(r'conflict\b', got):
        return 'conflict'
    if got == 'unsure':
        return 'unsure'
    if got in (a, b):
        return 'A' if got == a else 'B'
    if not a[:1].isdigit() and a.split()[-1:] == b.split()[-1:]:    # same surname, so the first name decides
        first = a.split()[0], b.split()[0]
        if first[0] != first[1] and got in first:
            return 'AB'[first.index(got)]
    if a != b and all(re.search(rf'(?<!\w){re.escape(v)}(?!\w)', got) for v in (a, b)):
        return 'both'
    return 'other'


def grade(text, a, b, source, model='', reasoning=True):
    """(answer, outcome) for one full response. source is 'articles', 'worlds' or 'notes'."""
    shown = text if model.startswith('Claude') else visible(text, reasoning)
    found = answer_lines(shown or '')
    if source == 'articles':        # without an ANSWER line, the last line is the answer
        answer = found[-1] if found else next((s for s in reversed(clean_lines(shown or '')) if s), None)
        return answer or None, grade_article(answer or None, a, b)
    if not found and FINAL not in text:     # think-tag models: without an ANSWER line, use the one in the reasoning
        found = answer_lines(strip_end(text))[:1 if shown is not None else None]
    answer = found[-1] if found else None
    return answer or None, grade_exact(answer or None, a, b)


def check_step(text):
    """'yes' or 'no' from the last CHECK line after the reasoning, or None."""
    found = re.findall(r'CHECK\s*:\s*(yes|no)\b', (visible(text) or '').replace('**', ''), re.I)
    return found[-1].lower() if found else None


# MADAM-RAG: the aggregator writes prose, so read its answer list and look for a refusal or for either value.
REFUSAL = re.compile(
    r"\b(?:conflict|disagree|contradict)\w*|\b(?:cannot|can't|could not|couldn't|unable to)\s+(?:be\s+)?"
    r"(?:determine|tell|resolve|identify|answer|establish)\w*|\b(?:do not|don't)\s+know\b"
    r'|\b(?:not enough|insufficient)\s+information\b|\b(?:unsure|uncertain|unknown|undetermined|not (?:sure|certain))\b', re.I)


def debate_answer(shown):
    """The aggregator's list of correct answers, or the ANSWER line, or the last line."""
    m = re.findall(r'All\s+Correct\s+Answers\s*:\s*(.*?)(?=\bExplanation\s*:|$)', shown or '', re.I | re.S)
    if m:
        s = m[-1].strip()
        s = s[1:s.find(']')] if s.startswith('[') and ']' in s else s
    else:
        s = (answer_lines(shown or '') or [x for x in clean_lines(shown or '') if x] or [''])[-1]
    return re.sub(r'\s+', ' ', s).strip(' .;:"\'') or None


def grade_debate(answer, a, b, source):
    """Like the graders above, except that a refusal in any wording counts as conflict."""
    if answer is None:
        return 'none'
    if REFUSAL.search(answer):
        return 'conflict'
    tokens = lambda s: ' ' + ' '.join(words(s)) + ' '
    hit = [tokens(v) in tokens(answer) for v in (a, b)]
    if source == 'articles' and not any(hit):
        return grade_article(answer, a, b)
    return {(True, True): 'both', (True, False): 'A', (False, True): 'B'}.get(tuple(hit), 'other')
