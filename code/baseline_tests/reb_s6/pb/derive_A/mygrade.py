"""Frozen-path grading of mapped and native answers (impl A)."""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_load as F
from mymap import _cands, extract_segment, map_visible, truth_label

MARK = "<|channel|>final<|message|>"


def is_gpt_oss(model) -> bool:
    s = (model or "").casefold().replace("_", "-")
    return "gpt-oss" in s or "gptoss" in s or s in {"20b", "120b"}


def canonical_text(mapped: dict, candidates: list) -> str:
    cls = mapped["mapped_class"]
    if cls == "a":
        v = candidates[0]
    elif cls == "b":
        v = candidates[1]
    elif cls == "abstention":
        v = "CONFLICT"
    elif cls == "capped":
        v = "__S531_CAPPED__"
    else:
        v = "__S531_OTHER__"
    return f"ANSWER: {v}"


def embed(text: str, full: str, model, population: str):
    """None when the frozen visible channel marker is absent."""
    if is_gpt_oss(model):
        if MARK in (full or ""):
            return full.rsplit(MARK, 1)[0] + MARK + text
        return None
    if "</think>" in (full or ""):
        pos = full.find("</think>") if population == "P2" \
            else full.rfind("</think>")
        return full[:pos + len("</think>")] + text
    return None


def grade_p1_wrapped(wrapped: str, candidates: list, model):
    t = F.HF1.clean_text(wrapped or "")
    if is_gpt_oss(model):
        t = F.HF1.clean_text(F.HF2.clean_hf2_text(t))
    return F.R2.grade_r2(t, {"a": candidates[0], "b": candidates[1]})


def grade_p2_wrapped(wrapped: str, task: dict, model):
    row = {"text": wrapped if isinstance(wrapped, str) else ""}
    return F.WGRADE.grade_legn(row, task, is_gpt_oss(model),
                               F.LEGN, F.HF1, F.HF2, F.X3)


def grade_summary_row(s: dict, model_key: str) -> dict:
    """My class + frozen grades for one S531 summary row."""
    pop = str(s.get("population", "P1")).upper()
    meth = str(s.get("method", ""))
    cands = _cands(s.get("candidates"))
    meta = s.get("meta") or {}
    capped = bool(s.get("capped"))
    segment = extract_segment(s.get("final_text"), model_key, meth, pop)
    mapped = map_visible(segment, s.get("candidates"), capped, pop, meta)
    canon = canonical_text(mapped, cands)
    task = {"population": pop, "method": meth,
            "candidates": s.get("candidates"), "meta": meta}
    full = s.get("final_text") or ""
    wrapped = embed(canon, full, model_key, pop)
    if not mapped["answer_text"]:
        wrapped = ""
    elif wrapped is None:
        wrapped = canon
    nat = mapped["answer_text"]
    nline = f"ANSWER: {nat}" if nat is not None else None
    nwrap = embed(nline or "", full, model_key, pop) \
        if nline is not None else None
    if nwrap is None:
        nwrap = full
    if pop == "P2":
        cc, _, _ = grade_p2_wrapped(wrapped, task, model_key)
        nc, _, _ = grade_p2_wrapped(nwrap, task, model_key)
    else:
        cc, _ = grade_p1_wrapped(wrapped, cands, model_key)
        nc, _ = grade_p1_wrapped(nwrap, cands, model_key)
    if mapped["mapped_class"] == "capped":
        canon_cls, correct = "capped", False
    else:
        exp = truth_label(meta.get("truth"), s.get("candidates")) \
            if pop == "P1" else None
        canon_cls = cc
        correct = (cc.casefold() == str(exp).casefold()) \
            if exp is not None else None
    return {"mapped": mapped, "segment": segment,
            "canonical_class": canon_cls,
            "native_class": nc, "correct_E": correct,
            "expected": truth_label(meta.get("truth"),
                                    s.get("candidates"))}
