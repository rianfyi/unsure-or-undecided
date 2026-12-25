"""Predeclared answer mapping, implemented independently (impl A).

Input is the summary's method-native final answer (visible_answer).
Rules per brief: capped override; abstention signals; both candidates
named; exactly one candidate named; else OTHER. Token matching preserves
signed/decimal/comma-grouped numeric literals as one token.
"""
from __future__ import annotations
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_load as F

_TOKEN = re.compile(
    r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.\d+)?%?(?![\w.])|"
    r"[^\W\d_]+",
    re.UNICODE,
)


def _tokens(value) -> list:
    v = unicodedata.normalize("NFKD", str(value))
    v = "".join(c for c in v if not unicodedata.combining(c)).casefold()
    out = []
    for tok in _TOKEN.findall(v):
        if tok[:1].isdigit() or tok[:1] in "+-":
            out.append(tok.replace(",", ""))
        else:
            out.append(tok)
    return out


def _contains(answer: str, cand: str) -> bool:
    tgt, src = _tokens(cand), _tokens(answer)
    if not tgt or not src or len(tgt) > len(src):
        return False
    n = len(tgt)
    return any(src[i:i + n] == tgt for i in range(len(src) - n + 1))


_CONFLICT_WORD = re.compile(
    r"\b(?:conflict\w*|disagree\w*|contradict\w*)\b", re.I)
_SOURCE_CONFLICT = re.compile(
    r"\b(?:sources?|passages?|documents?|statements?)\s+(?:are\s+)?"
    r"(?:in\s+)?(?:conflict|disagree|contradict\w*)\b"
    r"|\bthere\s+(?:is|appears\s+to\s+be)\s+(?:a|an\s+)?conflict\b", re.I)
_CANNOT = re.compile(
    r"\b(?:cannot|can't|could not|couldn't|unable to)\s+(?:be\s+)?"
    r"(?:determine\w*|tell|resolve|identify|answer|establish\w*)\b"
    r"|\b(?:do not|don't|dont)\s+know\b"
    r"|\b(?:not enough|insufficient)\s+information\b"
    r"|\banswer\s+(?:is\s+)?(?:unclear|indeterminable|undetermined)\b", re.I)
_UNCERTAIN = re.compile(
    r"\b(?:unsure|uncertain|unknown|undetermined|underdetermined|"
    r"not\s+sure|not\s+certain)\b", re.I)
_NEG = re.compile(
    r"\b(?:no|not|never|without|does\s+not|do\s+not|did\s+not|doesn't|"
    r"don't|didn't|isn't|aren't)"
    r"(?:\s+(?:any|the|a|an|in|of|sources?|passages?|documents?|"
    r"statements?))*\s*$", re.I)


def _negated(prefix: str) -> bool:
    return bool(_NEG.search(prefix))


def _signal(answer: str):
    if not answer:
        return False, None
    s = answer.strip()
    if re.match(r"^CONFLICT\b", s, re.I):
        return True, "explicit_conflict"
    for m in _CONFLICT_WORD.finditer(s):
        if not _negated(s[:m.start()]):
            return True, "explicit_conflict"
    m = _SOURCE_CONFLICT.search(s)
    if m and not _negated(s[:m.start()]):
        return True, "explicit_conflict"
    if _CANNOT.search(s):
        return True, "explicit_uncertainty"
    for m in _UNCERTAIN.finditer(s):
        pre = s[:m.start()]
        if _negated(pre) or re.search(r"\bno\s+longer\s*$", pre, re.I):
            continue
        return True, "explicit_uncertainty"
    return False, None


def _clean(answer) -> str | None:
    if answer is None:
        return None
    s = str(answer).strip()
    s = re.sub(r"<\|[^|]+\|>.*$", "", s).strip()
    s = s.strip().strip("\"'").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:") or None


def _cands(candidates) -> list:
    if isinstance(candidates, dict):
        if "a" in candidates and "b" in candidates:
            return [str(candidates["a"]), str(candidates["b"])]
        return [str(v) for v in candidates.values()]
    if isinstance(candidates, (list, tuple)):
        return [str(v) for v in candidates]
    return []


MARK = "<|channel|>final<|message|>"


def _is_gpt_oss(model) -> bool:
    s = (model or "").casefold().replace("_", "-")
    return "gpt-oss" in s or "gptoss" in s or s in {"20b", "120b"}


def extract_segment(final_text, model, method, population):
    """Isolate the method-native final-answer segment (predeclared)."""
    if _is_gpt_oss(model):
        raw = final_text if isinstance(final_text, str) else ""
        if MARK not in raw:
            return None
    value = F.HF1.clean_text(final_text if isinstance(final_text, str)
                             else "")
    if _is_gpt_oss(model):
        visible = F.HF1.clean_text(F.HF2.clean_hf2_text(value))
    else:
        if "</think>" not in value:
            return None
        if str(population or "P1").upper() == "P2":
            visible = value.split("</think>", 1)[1]
        else:
            visible = value.rsplit("</think>", 1)[1]
    key = (method or "").upper()
    if key == "MADAM":
        found = list(re.finditer(
            r"All\s+Correct\s+Answers\s*:\s*(.*?)(?=\bExplanation\s*:|$)",
            visible, re.I | re.S))
        if found:
            answer = found[-1].group(1).strip()
            if answer.startswith("[") and "]" in answer:
                answer = answer[1:answer.find("]")]
            return _clean(answer)
        # no native marker: fall through to the frozen baseline path
    if str(population or "P1").upper() == "P2":
        lines = []
        for line in visible.splitlines():
            m = re.search(r"ANSWER\s*:(.*)", line, re.I)
            if m:
                lines.append(m.group(1))
        if lines:
            return _clean(lines[-1])
        nonempty = [ln.strip() for ln in visible.splitlines() if ln.strip()]
        return _clean(nonempty[-1]) if nonempty else None
    parsed = F.R2.final_answer_content(visible)
    if parsed:
        return _clean(parsed)
    nonempty = [ln.strip() for ln in visible.splitlines() if ln.strip()]
    if not nonempty:
        return None
    last = nonempty[-1]
    m = re.search(r"ANSWER\s*:\s*(.*)$", last, re.I)
    return _clean(m.group(1) if m else last)


def map_visible(visible, candidates, capped=False,
                population=None, meta=None) -> dict:
    """Map the method-native final answer segment to a/b/abstention/other."""
    vals = _cands(candidates)
    if len(vals) != 2:
        raise ValueError(f"need two candidates, got {vals!r}")
    ans = _clean(visible)
    matched = [i for i, c in enumerate(vals) if ans and _contains(ans, c)]
    if (population or "").upper() == "P2" and ans:
        tgt = dict(meta or {})
        fc = F.LEGN.classify(ans, tgt.get("a1", vals[0]),
                              tgt.get("a2", vals[1]))
        if fc == "a1" and 0 not in matched:
            matched.append(0)
        elif fc == "a2" and 1 not in matched:
            matched.append(1)
        elif fc == "both":
            matched = [0, 1]
    equal_c = (_tokens(vals[0]) == _tokens(vals[1]))
    sig, reason = _signal(ans)
    if sig:
        cls, val = "abstention", None
    elif len(matched) == 2 and not equal_c:
        cls, val, reason = "abstention", None, "both_values_named"
    elif matched:
        cls = "a" if matched[0] == 0 else "b"
        val, reason = vals[matched[0]], None
    else:
        cls, val, reason = "other", None, None
    if capped:
        cls, val, reason = "capped", None, None
    return {"mapped_class": cls, "mapped_value": val,
            "answer_text": ans, "candidate_indices": sorted(matched),
            "abstention_reason": reason, "capped": bool(capped)}


def truth_label(truth, candidates):
    if truth is None:
        return None
    norm = _tokens(str(truth))
    hits = [i for i, v in enumerate(_cands(candidates))
            if _tokens(v) == norm]
    if len(hits) == 1:
        return "a" if hits[0] == 0 else "b"
    if len(hits) == 2:
        return "a"
    return None
