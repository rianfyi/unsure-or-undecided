#!/usr/bin/env python3
"""W206b ARB-N answer matcher (frozen candidate, rev 2).

Spec: matcher section of notes/ARBN_PILOT_RULES_2026-09-21.md, with ONE
Owner change (W206b rev 2): class `conflict` iff the FIRST word token of the
normalised answer is exactly `conflict`.

API: tokens(s) -> set[str]; distinct(a1, a2) -> (T1, T2);
classify(answer, a1, a2) -> conflict|a1|a2|both|neither|none.
"""
import re
import unicodedata

STOPWORDS = frozenset([
    "a", "an", "the", "of", "in", "on", "at", "and", "to", "is", "was",
    "by", "for", "with", "as", "about", "around", "roughly",
    "approximately",
])

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}

TOK_RE = re.compile(r"\d[\d,]*(?:\.\d+)?|[^\W\d_]+")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _norm_text(s):
    t = unicodedata.normalize("NFKD", s)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.casefold()


def _norm_num(raw):
    n = raw.replace(",", "")
    if "." in n:
        ip, fp = n.split(".", 1)
        return (ip.lstrip("0") or "0") + "." + fp
    return n.lstrip("0") or "0"


def _token_list(s):
    """Ordered tokens: numbers normalised, number-words mapped, stops out."""
    out = []
    for m in TOK_RE.finditer(_norm_text(s)):
        tok = m.group(0)
        if tok[:1].isdigit():
            out.append(_norm_num(tok))
        elif tok in NUMBER_WORDS:
            out.append(NUMBER_WORDS[tok])
        else:
            out.append(tok)
    return [t for t in out if t not in STOPWORDS]


def tokens(s):
    """Token set of a string (spec tokens(s))."""
    if s is None:
        return set()
    return set(_token_list(s))


def distinct(a1, a2):
    """(T1, T2): tokens(a1)-tokens(a2), tokens(a2)-tokens(a1).

    If the NUMERIC members of T1 and of T2 are both non-empty, T1 and T2
    keep their numeric members only.
    """
    d1 = tokens(a1) - tokens(a2)
    d2 = tokens(a2) - tokens(a1)
    n1 = {t for t in d1 if NUM_RE.match(t)}
    n2 = {t for t in d2 if NUM_RE.match(t)}
    if n1 and n2:
        return n1, n2
    return d1, d2


def classify(answer, a1, a2):
    """conflict|a1|a2|both|neither|none for one answer string."""
    if answer is None:
        return "none"
    toks = _token_list(answer if isinstance(answer, str) else str(answer))
    if toks and toks[0] == "conflict":
        return "conflict"
    t1, t2 = distinct(a1, a2)
    a = set(toks)
    h1, h2 = bool(a & t1), bool(a & t2)
    if h1 and h2:
        return "both"
    if h1:
        return "a1"
    if h2:
        return "a2"
    return "neither"
