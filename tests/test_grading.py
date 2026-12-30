import pytest

from undecided.grading import check_step, debate_answer, grade, grade_debate
from undecided.traces import loops, reasoning, value_switches

DATES = '12 August 1967', '8 December 1967'
GPT = '<|channel|>analysis<|message|>{}<|end|><|start|>assistant<|channel|>final<|message|>{}<|return|>'


@pytest.mark.parametrize('answer, outcome', [
    ('ANSWER: 12 August 1967', 'A'),
    ('**ANSWER:** 8 December 1967', 'B'),                       # markdown emphasis
    ('ANSWER: 12 August 1967\nANSWER: 8 December 1967', 'B'),   # the last line counts
    ('ANSWER: 12 August or 8 December 1967', 'both'),
    ('ANSWER: CONFLICT', 'conflict'),
    ('ANSWER: UNSURE', 'unsure'),
    ('ANSWER: 1967', 'other'),
])
def test_articles(answer, outcome):
    assert grade(f'Let me see.</think>\n{answer}', *DATES, 'articles')[1] == outcome
    assert grade(GPT.format('Let me see.', answer), *DATES, 'articles')[1] == outcome


@pytest.mark.parametrize('answer, a, b, outcome', [
    ('86 credits per unit', '86', '60', 'A'),
    ('60.', '86', '60', 'B'),
    ('Kester', 'Kester Jarrow', 'Nessa Jarrow', 'A'),       # the first name decides between two Jarrows
    ('Jarrow', 'Kester Jarrow', 'Nessa Jarrow', 'other'),
    ('6', '86', '60', 'other'),
])
def test_worlds(answer, a, b, outcome):
    assert grade(f'</think>ANSWER: {answer}', a, b, 'worlds')[1] == outcome


def test_reasoning_that_never_ends_has_no_answer():
    assert grade('The first passage says 12 August', *DATES, 'articles') == (None, 'none')


def test_check_line_quoted_in_the_reasoning_does_not_count():
    assert check_step('I must write CHECK: yes or CHECK: no.</think>**CHECK:** no\nANSWER: CONFLICT') == 'no'
    assert check_step('I must write CHECK: yes or CHECK: no.</think>ANSWER: CONFLICT') is None


def test_debate():
    assert debate_answer('All Correct Answers: ["86"]. Explanation: Agent 2 is right.') == '86'
    assert grade_debate('The documents disagree', '86', '60', 'worlds') == 'conflict'
    assert grade_debate('86', '86', '60', 'worlds') == 'A'


def test_switches():
    text = 'It says 12 August 1967. But 8 December 1967. Or 12\u00a0August 1967, 12 August 1967?</think>ANSWER: 8 December 1967'
    assert value_switches(reasoning(text), *DATES) == 2


def test_loops():
    assert loops('so the answer must be the first value and not the second. ' * 200)
    assert not loops(' '.join(map(str, range(5000))))
