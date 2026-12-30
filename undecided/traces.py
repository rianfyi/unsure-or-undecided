"""Measures on the reasoning text."""
import re

from .grading import THINK_END, strip_end


def reasoning(text):
    """The reasoning part of an open model's output."""
    if '<|channel|>analysis<|message|>' in text:
        parts = re.findall(r'<\|channel\|>analysis<\|message\|>(.*?)(?=<\|end\|>|<\|channel\|>|$)', text, re.S)
        return '\n'.join(strip_end(p) for p in parts)
    parts = THINK_END.split(text, maxsplit=1)
    return parts[0] if len(parts) == 2 else ''


def value_mentions(text, a, b):
    """Mentions of the two values in order, as (position, 'A' or 'B'). Longer matches win overlaps."""
    forms = [{' '.join(v.lower().split()), re.sub(r'\D', '', v)} - {''} for v in (a, b)]
    found = []
    for side, own, other in (('A', *forms), ('B', *forms[::-1])):
        for form in own - other:    # any whitespace may separate the words, including no-break spaces
            pattern = r'\s+'.join(map(re.escape, form.split()))
            found += [(m.start(), m.end(), side) for m in re.finditer(rf'(?<!\w){pattern}(?!\w)', text, re.I)]
    kept = []
    for start, end, side in sorted(found, key=lambda m: (m[0], m[0] - m[1])):
        if not kept or start >= kept[-1][1]:
            kept.append((start, end, side))
    return [(start, side) for start, _, side in kept]


def value_switches(text, a, b):
    """How often the reasoning moves from one value to the other."""
    sides = [side for _, side in value_mentions(text, a, b)]
    return sum(x != y for x, y in zip(sides, sides[1:]))


def loops(text, tail=4000, window=20000, size=50):
    """True if strings of 50 or more characters that recur in the last 20,000 cover half of the last 4,000."""
    w = text[-window:]
    n = min(tail, len(text))
    start = len(w) - n
    first, covered = {}, bytearray(n)
    for i in range(len(w) - size + 1):
        s = w[i:i + size]
        if first.setdefault(s, i) + size <= i and i >= start:
            covered[i - start:i - start + size] = b'\1' * size
    return sum(covered[:n]) >= n / 2 if n >= size else False


# What the reasoning is about. Both measures look at one sentence of the reasoning at a time.

SENTENCE = re.compile(r'(?<=[.!?])\s+|\n+')
INSTRUCTION = re.compile(r'instruction|operative|full answer|either value|either answer|\brule\b|\bprompt\b|system message|developer|(?:if|when) (?:the )?(?:two )?passages disagree|'
                         r'says nothing about|settles it|convenience', re.I)
UNCLEAR = re.compile(r'contradict|ambigu|confus|weird|strange|\bodd\b|unclear|paradox|inconsisten', re.I)
EXPECTED = re.compile(r"(?:expected|intended|desired|accepted) (?:final )?(?:answer|value|response|date|year|name|number|output)|"
                      r"(?:answer|value|response|date|year)s? (?:is |are |that is |that's )?(?:probably |likely |most likely )?(?:expected|intended)\b|"
                      r"(?:question|user|they|prompt|test|puzzle|problem|task|asker|system|grader)s? (?:probably |likely |might |may |would |is |are |also |just )*"
                      r"(?:expects?|expecting|looking for|intends?)\b|\bgrader|ground truth|answer key|correct answer (?:is|might|may|could|would) (?:probably|likely|be)|trick question", re.I)
FORMAT = re.compile(r'\bline\b|format|concise|explanation|answer:|short answer|single answer|\btext\b', re.I)


def topics(text):
    """Words of reasoning, words in sentences that name or quote the instruction, whether one of these sentences calls it
    unclear or contradictory, and how many sentences wonder which answer is expected (sentences about the format do not count)."""
    sentences = [s for s in SENTENCE.split(text) if s.strip()]
    about = [s for s in sentences if INSTRUCTION.search(s)]
    return dict(words=sum(len(s.split()) for s in sentences), instruction_words=sum(len(s.split()) for s in about),
                unclear=any(UNCLEAR.search(s) for s in about), expected=sum(bool(EXPECTED.search(s) and not FORMAT.search(s)) for s in sentences))
