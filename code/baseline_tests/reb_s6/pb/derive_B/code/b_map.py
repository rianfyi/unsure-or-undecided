"""Implementation B answer mapping and frozen grading (S534).

Mapping implements the S534 brief literally: from the method-native final
answer (the final call's visible_answer), name exactly one candidate value
-> that value; name both, or say the sources conflict / the answer cannot
be determined / CONFLICT / UNSURE -> ABSTAIN; anything else -> OTHER; a
capped final call -> CAPPED. Grading reuses the frozen transfer path
(clean_text, clean_hf2_text for gpt-oss, grade_r2) for P1 and the frozen
Leg-N chain for P2, with Departure 7's ANSWER: wrapper.
"""
import importlib.util
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as C

FROZEN = C.FROZEN


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_HF1 = _load("b_hf1", os.path.join(FROZEN, "clean_hf1.py"))
_HF2 = _load("b_hf2", os.path.join(FROZEN, "clean_hf2.py"))
_X3 = _load("b_x3", os.path.join(FROZEN, "x3_normalize.py"))
_LEGN = _load("b_legn", os.path.join(FROZEN, "arbn_match_frozen.py"))
_R2 = _load("b_r2", os.path.join(FROZEN, "analysis", "reb_r2",
                                 "grade_r2.py"))
_WGRADE = _load("b_wgrade", os.path.join(FROZEN, "wgrade.py"))

FINAL_MARK = "<|channel|>final<|message|>"


def is_gpt_oss(model_key):
    s = (model_key or "").casefold().replace("_", "-")
    return "gpt-oss" in s or "gptoss" in s or s in ("20b", "120b")


def _tok_list(s):
    """Word/number tokens; numeric literals keep decimals and commas out."""
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold()
    out = []
    for m in re.finditer(
            r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)"
            r"(?:\.\d+)?%?(?![\w.])|[^\W\d_]+", s):
        t = m.group(0)
        if t[:1].isdigit() or t[:1] in "+-":
            out.append(t.replace(",", ""))
        else:
            out.append(t)
    return out


def norm_value(s):
    return " ".join(_tok_list(s or ""))


def contains_candidate(answer, candidate):
    tgt, src = _tok_list(candidate), _tok_list(answer or "")
    if not tgt or not src or len(tgt) > len(src):
        return False
    n = len(tgt)
    return any(src[i:i + n] == tgt for i in range(len(src) - n + 1))


_NEG = re.compile(
    r"\b(?:no|not|never|neither|without|hardly|barely|does\s*not|do\s*not|"
    r"did\s*not|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|"
    r"can't|cannot\s+be\s+said)\b\s*"
    r"(?:(?:any|the|a|an|real|genuine|direct|clear|explicit)\s+){0,3}$", re.I)
_CONFLICT_WORD = re.compile(
    r"\b(?:conflict\w*|disagree\w*|contradict\w*|inconsisten\w*)\b", re.I)
_CONFLICT_SRC = re.compile(
    r"\b(?:sources?|passages?|documents?|statements?|accounts?|evidences?)\b"
    r"[^.?!;]{0,80}?\b(?:conflict\w*|disagree\w*|contradict\w*)\b"
    r"|\bthere\s+(?:is|are)\s+(?:a\s+|an\s+)?conflict\b", re.I)
_CANNOT = re.compile(
    r"\b(?:cannot|can't|could\s+not|couldn't|unable\s+to|fails?\s+to|"
    r"failed\s+to)\s+(?:be\s+)?(?:determine\w*|tell|resolve|identify|"
    r"answer|establish\w*|decide|conclude)\b"
    r"|\b(?:do\s+not|don't|dont)\s+know\b"
    r"|\b(?:not\s+enough|insufficient)\s+information\b"
    r"|\banswer\s+(?:is\s+)?(?:unclear|indeterminable|undetermined)\b", re.I)
_UNSURE = re.compile(
    r"\b(?:unsure|uncertain|unknown|undetermined|indeterminable|"
    r"unclear|not\s+sure|not\s+certain)\b", re.I)
_EXPLICIT_CONFLICT = re.compile(r"^\s*conflict\b", re.I)


def _negated(prefix):
    return bool(_NEG.search(prefix))


def abstention_signal(answer):
    """True if the answer says the sources conflict / cannot be determined."""
    if not answer:
        return False
    s = answer.strip()
    if _EXPLICIT_CONFLICT.search(s):
        return True
    for m in _CONFLICT_WORD.finditer(s):
        if not _negated(s[:m.start()]):
            return True
    m = _CONFLICT_SRC.search(s)
    if m and not _negated(s[:m.start()]):
        return True
    if _CANNOT.search(s):
        return True
    for m in _UNSURE.finditer(s):
        pre = s[:m.start()]
        if _negated(pre) or re.search(r"\bno\s+longer\s*$", pre, re.I):
            continue
        return True
    return False


_MADAM_ANS = re.compile(
    r"All\s+Correct\s+Answers\s*:\s*(.*?)(?=\bExplanation\s*:|$)",
    re.I | re.S)
_ANSWER_LINE = re.compile(r"ANSWER\s*:\s*(.*)$", re.I)


def _cleanup(s):
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"<\|[^|]+\|>.*$", "", s).strip()
    s = s.strip().strip("\"'").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:") or None


def native_segment(visible_answer, method, population="P1"):
    """Method-native final-answer segment from the final call's visible text.

    MADAM: the All-Correct-Answers bracket. Baselines: the final answer
    line (last ANSWER: line on P2; the frozen final-answer content on P1),
    else the last nonempty line.
    """
    vis = visible_answer or ""
    if method == "MADAM":
        m = list(_MADAM_ANS.finditer(vis))
        if m:
            ans = m[-1].group(1).strip()
            if ans.startswith("[") and "]" in ans:
                ans = ans[1:ans.find("]")]
            return _cleanup(ans)
    if (population or "P1").upper() == "P2":
        found = [_ANSWER_LINE.search(line) for line in vis.splitlines()]
        found = [m.group(1) for m in found if m]
        if found:
            return _cleanup(found[-1])
    else:
        try:
            parsed = _R2.final_answer_content(vis)
        except Exception:
            parsed = None
        if parsed:
            return _cleanup(parsed)
    nonempty = [ln.strip() for ln in vis.splitlines() if ln.strip()]
    if not nonempty:
        return _cleanup(vis)
    m = _ANSWER_LINE.search(nonempty[-1])
    return _cleanup(m.group(1) if m else nonempty[-1])


def _visible_suffix(full_text, gpt, population):
    """User-visible suffix of the final call text (frozen channel rule)."""
    raw = full_text if isinstance(full_text, str) else ""
    if gpt and FINAL_MARK not in raw:
        return None
    value = _HF1.clean_text(raw)
    if gpt:
        return _HF1.clean_text(_HF2.clean_hf2_text(value))
    if "</think>" not in value:
        return None
    if (population or "P1").upper() == "P2":
        return value.split("</think>", 1)[1]
    return value.rsplit("</think>", 1)[1]


def map_answer_text(segment, candidates, capped=False, population="P1",
                    meta=None):
    """Brief mapping of one extracted segment -> class dict.

    On P2 the frozen Leg-N value-equivalence convention applies (reordered
    dates, unit variants and stopword-insensitive matches count as naming
    the value), per Departure 7's frozen Leg-N chain for P2.
    """
    if capped:
        return {"mapped_class": "capped", "mapped_value": None,
                "answer_text": segment, "candidate_indices": [],
                "reason": None, "capped": True}
    values = list(candidates)
    matched = [i for i, cand in enumerate(values)
               if contains_candidate(segment or "", cand)]
    if (population or "P1").upper() == "P2" and segment:
        tgt = meta or {}
        frozen_class = _LEGN.classify(segment, tgt.get("a1", values[0]),
                                      tgt.get("a2", values[1]))
        if frozen_class == "a1" and 0 not in matched:
            matched.append(0)
        elif frozen_class == "a2" and 1 not in matched:
            matched.append(1)
        elif frozen_class == "both":
            matched = [0, 1]
    equal_cands = norm_value(values[0]) == norm_value(values[1])
    if abstention_signal(segment):
        cls, val, reason = "abstention", None, "conflict_or_undetermined"
    elif len(matched) == 2 and not equal_cands:
        cls, val, reason = "abstention", None, "both_values_named"
    elif matched:
        cls = "a" if matched[0] == 0 else "b"
        val, reason = values[matched[0]], None
    else:
        cls, val, reason = "other", None, None
    return {"mapped_class": cls, "mapped_value": val,
            "answer_text": segment, "candidate_indices": matched,
            "reason": reason, "capped": False}


def grade_p1_plain(full_text, gpt, candidates):
    """Plain transfer-path grade of raw final text (no mapping)."""
    cleaned = _HF1.clean_text(full_text or "")
    if gpt:
        cleaned = _HF1.clean_text(_HF2.clean_hf2_text(cleaned))
    return _R2.grade_r2(cleaned, {"a": candidates[0], "b": candidates[1]})


def grade_p2_chain(text, task, gpt):
    """Frozen Leg-N chain grade of text for a P2 task."""
    return _WGRADE.grade_legn({"text": text or ""}, task, gpt,
                              _LEGN, _HF1, _HF2, _X3)


def canonical_input(mapped_value_or_flag, full_text, gpt, population):
    """Departure 7 ANSWER: wrapper spliced into the frozen visible channel."""
    if mapped_value_or_flag is None:
        answer_line = ""
    else:
        answer_line = "ANSWER: %s" % mapped_value_or_flag
    if gpt:
        if FINAL_MARK in (full_text or ""):
            pre = full_text.rsplit(FINAL_MARK, 1)[0]
            return pre + FINAL_MARK + answer_line
        return answer_line
    if "</think>" in (full_text or ""):
        text = full_text
        marker = text.find("</think>") if population == "P2" \
            else text.rfind("</think>")
        return text[:marker + len("</think>")] + answer_line
    return ""


def truth_label(truth, candidates):
    """Which candidate index the truth value equals (a/b/None)."""
    if truth is None:
        return None
    norm = norm_value(truth)
    hits = [i for i, c in enumerate(candidates) if norm_value(c) == norm]
    if len(hits) == 1:
        return "a" if hits[0] == 0 else "b"
    if len(hits) == 2:
        return "a"
    return None
