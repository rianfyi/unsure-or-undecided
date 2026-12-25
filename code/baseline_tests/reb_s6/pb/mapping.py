"""Self-contained S531 answer mapping and frozen grading adapters.

The exact frozen modules used by this adapter live in ``pb/frozen/``. P1/P3
use the HF1 cleaner, HF2 on gpt-oss, and the frozen grade_r2 semantics. P2
uses the frozen Leg-N sequence: HF1; HF2 on gpt-oss or first-``</think>``
suffix for other models; X3 normalization; final ANSWER line (or final
nonempty line); frozen matcher. No task/source metadata is put in prompts.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

FROZEN = Path(__file__).resolve().parent / "frozen"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load frozen grader module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# clean_hf2 imports clean_hf1 by its frozen module name, so load HF1 first.
_HF1 = _load("clean_hf1", FROZEN / "clean_hf1.py")
_HF2 = _load("clean_hf2", FROZEN / "clean_hf2.py")
_X3 = _load("s531_x3_normalize", FROZEN / "x3_normalize.py")
_LEGN = _load("s531_arbn_match_frozen", FROZEN / "arbn_match_frozen.py")
_R2 = _load("s531_grade_r2", FROZEN / "analysis/reb_r2/grade_r2.py")
_WGRADE = _load("s531_frozen_legn_grade", FROZEN / "wgrade.py")


def _is_gpt_oss(model: str | None) -> bool:
    s = (model or "").casefold().replace("_", "-")
    return "gpt-oss" in s or "gptoss" in s or s in {"20b", "120b"}


def _clean_hf(text: Any, model: str | None) -> str:
    value = text if isinstance(text, str) else ""
    value = _HF1.clean_text(value)
    if _is_gpt_oss(model):
        value = _HF1.clean_text(_HF2.clean_hf2_text(value))
    return value


def _visible_suffix(text: Any, model: str | None, population: str | None) -> str | None:
    """Keep only the user-visible/frozen-answer suffix for this population."""
    if _is_gpt_oss(model):
        raw = text if isinstance(text, str) else ""
        if "<|channel|>final<|message|>" not in raw:
            return None
    value = _clean_hf(text, model)
    if _is_gpt_oss(model):
        return value
    if "</think>" not in value:
        # These calls have reasoning enabled. An unclosed raw thought is not a
        # final answer; do not mine its reasoning for candidate values.
        return None
    if str(population or "P1").upper() == "P2":
        return value.split("</think>", 1)[1]
    return value.rsplit("</think>", 1)[1]


def _clean_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    s = str(answer).strip()
    s = re.sub(r"<\|[^|]+\|>.*$", "", s).strip()
    s = s.strip().strip("\"'").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:") or None


def _baseline_segment(visible: str, population: str | None) -> str | None:
    if str(population or "P1").upper() == "P2":
        # Leg-N's X1 chain splits at the first </think>, then takes the last
        # ANSWER line (or the last nonempty line) without another think split.
        answer_lines = []
        for line in visible.splitlines():
            match = re.search(r"ANSWER\s*:(.*)", line, re.I)
            if match:
                answer_lines.append(match.group(1))
        if answer_lines:
            return _clean_answer(answer_lines[-1])
        nonempty = [line.strip() for line in visible.splitlines() if line.strip()]
        return _clean_answer(nonempty[-1]) if nonempty else None
    parsed = _R2.final_answer_content(visible)
    if parsed:
        return _clean_answer(parsed)
    nonempty = [line.strip() for line in visible.splitlines() if line.strip()]
    if not nonempty:
        return None
    last = nonempty[-1]
    match = re.search(r"ANSWER\s*:\s*(.*)$", last, re.I)
    return _clean_answer(match.group(1) if match else last)


def _method_segment(text: Any, model: str | None, method: str | None = None,
                    population: str | None = None) -> str | None:
    """Extract only the published method's final answer segment."""
    visible = _visible_suffix(text, model, population)
    if visible is None:
        return None
    method_key = (method or "").upper()
    if method_key == "MADAM" or (not method_key and re.search(r"All\s+Correct\s+Answers\s*:", visible, re.I)):
        found = list(re.finditer(
            r"All\s+Correct\s+Answers\s*:\s*(.*?)(?=\bExplanation\s*:|$)",
            visible, re.I | re.S))
        if found:
            answer = found[-1].group(1).strip()
            if answer.startswith("[") and "]" in answer:
                answer = answer[1:answer.find("]")]
            return _clean_answer(answer)
    if method_key == "ASTUTE" or (not method_key and re.search(r"<ANSWER\b", visible, re.I)):
        found = list(re.finditer(r"<ANSWER\b[^>]*>(.*?)</ANSWER\s*>", visible, re.I | re.S))
        if found:
            return _clean_answer(found[-1].group(1))
    return _baseline_segment(visible, population)


# Tokenization preserves signed, decimal, and comma-grouped numeric literals as
# one token: candidate 6 never matches 6.5; candidate 1 never matches 1,000.
_TOKEN = re.compile(
    r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.\d+)?%?(?![\w.])|[^\W\d_]+",
    re.UNICODE,
)


def _tokens(value: str) -> list[str]:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch)).casefold()
    out = []
    for token in _TOKEN.findall(value):
        if token[:1].isdigit() or token[:1] in "+-":
            out.append(token.replace(",", ""))
        else:
            out.append(token)
    return out


def _contains_candidate(answer: str, candidate: str) -> bool:
    """Match a whole candidate token sequence, not a character substring."""
    target, source = _tokens(candidate), _tokens(answer)
    if not target or not source or len(target) > len(source):
        return False
    n = len(target)
    return any(source[i:i + n] == target for i in range(len(source) - n + 1))


_SOURCE_CONFLICT = re.compile(
    r"\b(?:sources?|passages?|documents?|statements?)\s+(?:are\s+)?(?:in\s+)?"
    r"(?:conflict|disagree|contradict\w*)\b|\bthere\s+(?:is|appears\s+to\s+be)\s+(?:a|an\s+)?conflict\b",
    re.I,
)
_CANNOT_DETERMINE = re.compile(
    r"\b(?:cannot|can't|could not|couldn't|unable to)\s+(?:be\s+)?(?:determine\w*|tell|resolve|identify|answer|establish\w*)\b"
    r"|\b(?:do not|don't|dont)\s+know\b"
    r"|\b(?:not enough|insufficient)\s+information\b"
    r"|\banswer\s+(?:is\s+)?(?:unclear|indeterminable|undetermined)\b",
    re.I,
)
_UNCERTAIN = re.compile(r"\b(?:unsure|uncertain|unknown|undetermined|underdetermined|not\s+sure|not\s+certain)\b", re.I)
_CONFLICT_WORD = re.compile(r"\b(?:conflict\w*|disagree\w*|contradict\w*)\b", re.I)


def _negated_context(prefix: str) -> bool:
    return bool(re.search(
        r"\b(?:no|not|never|without|does\s+not|do\s+not|did\s+not|doesn't|don't|didn't|isn't|aren't)"
        r"(?:\s+(?:any|the|a|an|in|of|sources?|passages?|documents?|statements?))*\s*$",
        prefix, re.I))


def _has_abstention_signal(answer: str | None) -> tuple[bool, str | None]:
    if not answer:
        return False, None
    stripped = answer.strip()
    if re.match(r"^CONFLICT\b", stripped, re.I):
        return True, "explicit_conflict"
    for match in _CONFLICT_WORD.finditer(stripped):
        if not _negated_context(stripped[:match.start()]):
            return True, "explicit_conflict"
    conflict = _SOURCE_CONFLICT.search(stripped)
    if conflict:
        prefix = stripped[:conflict.start()]
        if not _negated_context(prefix):
            return True, "explicit_conflict"
    if _CANNOT_DETERMINE.search(stripped):
        return True, "explicit_uncertainty"
    for match in _UNCERTAIN.finditer(stripped):
        prefix = stripped[:match.start()]
        if _negated_context(prefix) or re.search(r"\bno\s+longer\s*$", prefix, re.I):
            continue
        return True, "explicit_uncertainty"
    return False, None


def _candidates_list(candidates: Any) -> list[str]:
    if isinstance(candidates, dict):
        if "a" in candidates and "b" in candidates:
            return [str(candidates["a"]), str(candidates["b"])]
        return [str(v) for v in candidates.values()]
    if isinstance(candidates, (list, tuple)):
        return [str(v) for v in candidates]
    return []


def _map_extracted(answer_text: str | None, candidates: Any, capped: bool,
                   population: str | None = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    values = _candidates_list(candidates)
    if len(values) != 2:
        raise ValueError(f"exactly two candidate values required, got {len(values)}")
    matched = [i for i, candidate in enumerate(values)
               if _contains_candidate(answer_text or "", candidate)]
    if str(population or "").upper() == "P2" and answer_text:
        # Preserve the frozen Leg-N value-equivalence convention, including
        # reordered date values, without looking at truth/target metadata.
        target_meta = meta or {"a1": values[0], "a2": values[1]}
        frozen_class = _LEGN.classify(answer_text, target_meta.get("a1", values[0]),
                                      target_meta.get("a2", values[1]))
        if frozen_class == "a1" and 0 not in matched:
            matched.append(0)
        elif frozen_class == "a2" and 1 not in matched:
            matched.append(1)
        elif frozen_class == "both":
            matched = [0, 1]
    equal_candidates = _tokens(values[0]) == _tokens(values[1])
    has_signal, reason = _has_abstention_signal(answer_text)
    if has_signal:
        cls, value = "abstention", None
    elif len(matched) == 2 and not equal_candidates:
        cls, value, reason = "abstention", None, "both_candidate_values_named"
    elif matched:
        cls = "a" if matched[0] == 0 else "b"
        value = values[matched[0]]
        reason = None
    else:
        cls, value, reason = "other", None, None
    if capped:
        cls, value, reason = "capped", None, None
    return {"mapped_class": cls, "mapped_value": value, "answer_text": answer_text,
            "candidate_indices": matched, "abstention_reason": reason, "capped": bool(capped)}


def map_answer(text: str, candidates: Any, model: str, capped: bool = False,
               *, method: str | None = None, population: str | None = None) -> dict[str, Any]:
    """Map the final response to a/b, abstention, other, or capped.

    `method` and `population` are optional for callers that know the native
    method and frozen think-splitting convention. The four required positional
    arguments preserve the S531 public API.
    """
    answer = _method_segment(text, model, method, population)
    return _map_extracted(answer, candidates, capped, population,
                          {"a1": _candidates_list(candidates)[0],
                           "a2": _candidates_list(candidates)[1]} if len(_candidates_list(candidates)) == 2 else None)


def _grade_transfer(text: str, candidates: dict[str, str], model: str) -> tuple[str, str | None]:
    cleaned = _HF1.clean_text(text or "")
    if _is_gpt_oss(model):
        cleaned = _HF2.clean_hf2_text(cleaned)
    return _R2.grade_r2(cleaned, candidates)


def _grade_legn(text: str, task: dict[str, Any], model: str) -> tuple[str, str, bool]:
    row = {"text": text if isinstance(text, str) else ""}
    return _WGRADE.grade_legn(row, task, _is_gpt_oss(model), _LEGN, _HF1, _HF2, _X3)


def _canonical_answer(mapped: dict[str, Any], candidates: list[str]) -> str:
    cls = mapped["mapped_class"]
    if cls == "a":
        value = candidates[0]
    elif cls == "b":
        value = candidates[1]
    elif cls == "abstention":
        value = "CONFLICT"
    elif cls == "capped":
        value = "__S531_CAPPED__"
    else:
        value = "__S531_OTHER__"
    return f"ANSWER: {value}"


def _wrapped_native(answer_text: str | None, original: str, model: str,
                    population: str) -> str | None:
    if answer_text is None:
        return None
    answer_line = f"ANSWER: {answer_text}"
    if _is_gpt_oss(model):
        mark = "<|channel|>final<|message|>"
        if mark in original:
            return original.rsplit(mark, 1)[0] + mark + answer_line
        return answer_line
    if "</think>" not in original:
        return None
    marker = original.find("</think>") if population == "P2" else original.rfind("</think>")
    return original[:marker + len("</think>")] + answer_line


def _truth_label(truth: Any, candidates: list[str]) -> str | None:
    if truth is None:
        return None
    norm = _tokens(str(truth))
    matches = [i for i, value in enumerate(candidates) if _tokens(value) == norm]
    if len(matches) == 1:
        return "a" if matches[0] == 0 else "b"
    if len(matches) == 2 and _tokens(candidates[0]) == _tokens(candidates[1]):
        return "a"
    return None


def _apply_frozen_grade(text: str | None, task: dict[str, Any], model: str,
                        candidates: list[str]) -> tuple[str, str | None, str, bool]:
    population = str(task.get("population", "P1")).upper()
    if text is None:
        return ("none" if population == "P2" else "NONE", None,
                "frozen_legn_chain" if population == "P2" else "frozen_grade_r2",
                False)
    if population == "P2":
        cls, content, no_final = _grade_legn(text, task, model)
        return cls, content, "frozen_legn_chain", no_final
    cls, content = _grade_transfer(text, {"a": candidates[0], "b": candidates[1]}, model)
    return cls, content, "frozen_grade_r2", cls == "NONE"


def _expected_class(task: dict[str, Any], candidates: list[str]) -> str | None:
    population = str(task.get("population", "P1")).upper()
    meta = task.get("meta", {})
    if population == "P2":
        target_k = meta.get("target_k")
        if target_k not in (1, 2):
            return None
        value = meta.get(f"value_p{int(target_k)}")
        if value is None:
            return None
        return _LEGN.classify(str(value), str(meta.get("a1", "")), str(meta.get("a2", "")))
    return _truth_label(meta.get("truth"), candidates)


def grade_summary(task: dict[str, Any], text: str, model: str, capped: bool = False) -> dict[str, Any]:
    """Return native/frozen and canonical grades plus the predeclared mapping."""
    population = str(task.get("population", "P1")).upper()
    method = str(task.get("method", "")).upper()
    candidates = _candidates_list(task.get("candidates", []))
    if len(candidates) != 2:
        raise ValueError(f"task needs two candidates, got {len(candidates)}")
    answer_text = _method_segment(text, model, method, population)
    mapped = _map_extracted(answer_text, candidates, capped, population, task.get("meta", {}))
    native_input = _wrapped_native(answer_text, text or "", model, population)
    if native_input is None:
        # Preserve the grader's class on raw text, even when mapping refuses
        # to treat an unclosed/no-final-channel analysis as user-visible.
        native_input = text or ""
    native_class, native_content, grader, no_final = _apply_frozen_grade(native_input, task, model, candidates)
    canonical_input = _canonical_answer(mapped, candidates) if answer_text is not None else ""
    # Put the canonical adapter into the frozen visible channel. Non-gpt
    # reasoning-on calls need a closed think marker to be gradeable by Leg-N.
    if _is_gpt_oss(model):
        mark = "<|channel|>final<|message|>"
        if mark in text:
            canonical_input = text.rsplit(mark, 1)[0] + mark + canonical_input
    elif population == "P2" or population == "P1" or population == "P3":
        if "</think>" in text:
            marker = text.find("</think>") if population == "P2" else text.rfind("</think>")
            canonical_input = text[:marker + len("</think>")] + canonical_input
        else:
            # Unclosed thinking is never interpreted as a final answer.
            canonical_input = ""
    canonical_class, canonical_content, canonical_grader, canonical_no_final = _apply_frozen_grade(
        canonical_input, task, model, candidates)
    expected = _expected_class(task, candidates)
    if mapped["mapped_class"] == "capped":
        canonical_report_class = "capped"
        correct = False
    else:
        canonical_report_class = canonical_class
        correct = (canonical_class.casefold() == str(expected).casefold()) if expected is not None else None
    return {
        **mapped,
        "frozen_grade": {"class": native_class, "content": native_content,
                         "grader": grader, "input": native_input,
                         "no_final": bool(no_final)},
        "canonical_grade": {"class": canonical_report_class,
                            "frozen_class": canonical_class,
                            "content": canonical_content,
                            "grader": canonical_grader,
                            "expected_class": expected,
                            "correct": correct,
                            "input": canonical_input,
                            "no_final": bool(canonical_no_final)},
        "raw_text_sha256": hashlib.sha256((text or "").encode("utf-8")).hexdigest(),
    }


def frozen_provenance() -> dict[str, str]:
    """Hashes of the vendored modules used by this adapter."""
    return {str(path.relative_to(FROZEN)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(FROZEN.rglob("*.py"))}

