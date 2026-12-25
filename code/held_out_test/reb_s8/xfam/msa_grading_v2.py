"""R1 runner-auxiliary grader.

The Study 3 runner import (`msa_grading_v2.grade_v2`) no longer exists
in the run folder, and the runner exits(2) without it. This module
restores the import with normalized exact-match semantics ("Golds are
exact strings", analysis/w189/GRADING_MAP.md; same stub the W179 unit
test uses). It fills only the runner's auxiliary `follows` column:
derivation re-grades every row from raw text with the frozen Study 3
chain (deriv_A/tx.py legn_class), so estimands cannot depend on this.
"""


def _norm(s):
    import re
    return re.sub(r"\s+", " ", "".join(
        ch for ch in str(s) if ch.isalnum() or ch.isspace()
        ).casefold()).strip()


def grade_v2(answer, gold):
    """1 when normalized answer equals normalized gold, else 0."""
    if answer is None or gold is None:
        return 0
    return 1 if _norm(answer) == _norm(gold) and _norm(answer) else 0
