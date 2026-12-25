"""X3 (PF3): markdown-emphasis strip, AFTER HF1 (+HF2) BEFORE grader.

On the final ANSWER line only, remove `*`, backtick, and non-word-internal
`_` markers, then strip surrounding whitespace. All other lines unchanged.
"""
import re

_ANS = re.compile(r"ANSWER\s*:", re.IGNORECASE)
_US = re.compile(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")


def x3_normalize(text):
    if not isinstance(text, str):
        return text
    parts = text.split("\n")
    tgt = None
    for i, ln in enumerate(parts):
        probe = ln.replace("`", "").replace("*", "").replace("_", "")
        if _ANS.search(probe):
            tgt = i
    if tgt is None:
        return text
    ln = parts[tgt]
    ln = ln.replace("`", "").replace("*", "")
    ln = _US.sub("", ln)
    parts[tgt] = ln.strip()
    return "\n".join(parts)


def selftest():
    cases = [
        ("**ANSWER: 66**", "ANSWER: 66"),
        ("ANSWER: **66**", "ANSWER: 66"),
        ("*ANSWER:* 66", "ANSWER: 66"),
        ("ANSWER: `66`", "ANSWER: 66"),
        ("ANSWER: Bela_Farley", "ANSWER: Bela_Farley"),
        ("ANSWER: CONFLICT", "ANSWER: CONFLICT"),
        ("**ANSWER: CONFLICT**", "ANSWER: CONFLICT"),
        ("no answer here", "no answer here"),
        ("ANSWER: **Bela_Farley**", "ANSWER: Bela_Farley"),
        ("ANSWER: Alice\nsome text\n**ANSWER: 66**  ",
         "ANSWER: Alice\nsome text\nANSWER: 66"),
        ("_ANSWER_: 66", "ANSWER: 66"),
        ("  ANSWER: __66__  ", "ANSWER: 66"),
    ]
    for i, (inp, exp) in enumerate(cases):
        got = x3_normalize(inp)
        assert got == exp, "case %d: %r -> %r want %r" % (i, inp, got, exp)
    print("selftest: %d/%d PASS" % (len(cases), len(cases)))


if __name__ == "__main__":
    selftest()
