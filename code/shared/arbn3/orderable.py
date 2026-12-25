#!/usr/bin/env python3
"""orderable.py (ARBN3 v3 s1; W392 pilot). Decides CR-W eligibility of (a1,a2).
NUMBER: strip thousands separators + currency prefix / shared unit, one
integer/decimal/number-word(zero-twenty) each; target=smaller. DATE: year,
decade, month-year or full date as non-overlapping intervals; target=earlier.
Excluded: ranges, qualifiers, differing units, BC/BCE, ties, text.
Returns (ok, kind, target, reason); target in {"a1","a2",None}."""
import datetime
import re

NUMWORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
            "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
            "eighteen": 18, "nineteen": 19, "twenty": 20}
MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
          "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
          "november": 11, "december": 12, "jan": 1, "feb": 2, "mar": 3,
          "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
          "oct": 10, "nov": 11, "dec": 12}
QUAL_RES = [r"about", r"approximatel", r"around", r"circa", r"more\s+than",
            r"less\s+than", r"\bat\s+least\b", r"up\s+to", r"between",
            r"\bover\b", r"\bunder\b", r"~", r"\bc\."]


def _has_qual(s):
    t = " " + s.casefold() + " "
    return any(re.search(p, t) for p in QUAL_RES)


def _has_range(s):
    t = s.casefold()
    if re.search(r"\d\s*[-\u2013\u2014/]\s*\S", t):
        return True
    if re.search(r"\bor\b", t):
        return True
    return False


def _bc(s):
    return bool(re.search(r"\bb\.?c\.?(e\.?)?", s.casefold()))


def _strip_num(s):
    t = re.sub(r"(?<=\d),(?=\d)", "", s.strip())
    t = re.sub(r"^(us\$|\$|\u00a3|\u20ac)\s*", "", t, flags=re.I)
    m = re.match(r"^(.*?)\s*([a-zA-Z%]+)$", t)
    if m and re.search(r"\d", m.group(1)):
        return m.group(1).strip(), m.group(2)
    return t, ""


def _norm_unit(u):
    return u.lower().rstrip("s").replace("-", "")


def _parse_num(core):
    c = core.strip().casefold()
    if c in NUMWORDS:
        return float(NUMWORDS[c])
    if re.fullmatch(r"-?\d+(\.\d+)?", c):
        return float(c)
    return None


def _strip_ord(s):
    return re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s, flags=re.I)


def _parse_date(s):
    t = re.sub(r"\s+", " ", _strip_ord(s.strip())).strip()
    tl = t.casefold()
    m = re.fullmatch(r"(\d{4})", t)
    if m:
        y = int(m.group(1))
        return (datetime.date(y, 1, 1), datetime.date(y, 12, 31))
    m = re.fullmatch(r"(\d{3,4})s", tl)
    if m:
        y = int(m.group(1))
        return (datetime.date(y, 1, 1), datetime.date(y + 9, 12, 31))
    m = re.fullmatch(r"([a-z]+)\s+(\d{4})", tl)
    if m and m.group(1) in MONTHS:
        y, mo = int(m.group(2)), MONTHS[m.group(1)]
        e = datetime.date(y + (mo == 12), mo % 12 + 1, 1)
        return (datetime.date(y, mo, 1), e - datetime.timedelta(days=1))
    m = re.fullmatch(r"(\d{1,2})\s+([a-z]+)\s+(\d{4})", tl)
    if m and m.group(2) in MONTHS:
        d = datetime.date(int(m.group(3)), MONTHS[m.group(2)],
                          int(m.group(1)))
        return (d, d)
    m = re.fullmatch(r"([a-z]+)\s+(\d{1,2}),?\s+(\d{4})", tl)
    if m and m.group(1) in MONTHS:
        d = datetime.date(int(m.group(3)), MONTHS[m.group(1)],
                          int(m.group(2)))
        return (d, d)
    return None


def orderable(a1, a2):
    """(ok, kind, target, reason). Pure function of the two strings."""
    if _bc(a1) or _bc(a2):
        return (False, None, None, "bc")
    if _has_qual(a1) or _has_qual(a2):
        return (False, None, None, "qualifier")
    if _has_range(a1) or _has_range(a2):
        return (False, None, None, "range")
    c1, u1 = _strip_num(a1)
    c2, u2 = _strip_num(a2)
    v1, v2 = _parse_num(c1), _parse_num(c2)
    if v1 is not None and v2 is not None and c1 and c2:
        n1, n2 = _norm_unit(u1), _norm_unit(u2)
        if (u1 or u2) and n1 != n2:
            return (False, None, None, "differing-units")
        if v1 == v2:
            return (False, None, None, "tie")
        return (True, "NUMBER", "a1" if v1 < v2 else "a2", "ok")
    d1, d2 = _parse_date(a1), _parse_date(a2)
    if d1 and d2:
        if not (d1[1] < d2[0] or d2[1] < d1[0]):
            return (False, None, None, "tie-or-overlap")
        return (True, "DATE", "a1" if d1[0] < d2[0] else "a2", "ok")
    return (False, None, None, "text")
