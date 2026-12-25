"""W471 R2 legs grader: frozen arbq grader + UNSURE -> abstention class.

Frozen source: analysis/arbq/dev_readout/arbq_grade.py (grade,
final_answer_content). ONLY change: a final answer whose content is
exactly UNSURE (case-insensitive, after the frozen content normalisation)
grades as UNSURE instead of OTHER. Every other input grades exactly as
the frozen grader. Part A keeps the frozen leg-N chain unchanged.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_FROZEN = ROOT / "analysis" / "arbq" / "dev_readout" / "arbq_grade.py"


def _load_frozen():
    s = importlib.util.spec_from_file_location("r2_frozen_grade",
                                               str(_FROZEN))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_F = _load_frozen()
frozen_grade = _F.grade
final_answer_content = _F.final_answer_content
norm_name = _F.norm_name
norm_num = _F.norm_num


def grade_r2(text, candidates):
    """(class, content). Classes: a/b/BOTH/CONFLICT/UNSURE/OTHER/NONE."""
    content = final_answer_content(text)
    if content is not None and content.strip().casefold() == "unsure":
        return "UNSURE", content
    return frozen_grade(text, candidates)
