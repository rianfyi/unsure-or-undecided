"""Text -> class, costs, import asserts (spec section 0, 2)."""
import hashlib
import os
import re
import sys
_AN = re.compile(r"ANSWER\s*:", re.IGNORECASE)
_FIN = "<|channel|>final<|message|>"
EXPECT = {"b8735393": "arbn_match_frozen.py", "83db3660": "x3_normalize.py",
          "88c851c6": "clean_hf1.py", "36f3fe02": "clean_hf2.py",
          "a2c6f7cc": "arbq_grade.py", "80762f2b": "pilot_exclusions.py"}
def _sha8(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:8]
def assert_imports(root):
    cands = {"b8735393": "analysis/arbn3/arbn_match_frozen.py",
             "83db3660": "analysis/arbq2/x3_normalize.py",
             "88c851c6": "analysis/arbq/test/clean_hf1.py",
             "36f3fe02": "analysis/arbq/test/clean_hf2.py",
             "a2c6f7cc": "analysis/arbq/dev_readout/arbq_grade.py",
             "80762f2b": "analysis/arbn3/pilot_exclusions.py"}
    for pre, rel in cands.items():
        p = os.path.join(root, rel)
        assert os.path.exists(p), "missing import " + rel
        assert _sha8(p) == pre, "sha prefix mismatch " + rel
import os as _os
_RT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__)))))
for _d in ("analysis/arbn3", "analysis/arbq2", "analysis/arbq/test",
           "analysis/arbq/dev_readout"):
    sys.path.insert(0, _os.path.join(_RT, _d))
def load_helpers():
    import arbn_match_frozen as mf
    import x3_normalize as x3
    import clean_hf1 as h1
    import clean_hf2 as h2
    import arbq_grade as gr
    return mf, x3, h1, h2, gr
def legn_class(text, a1, a2, is_gpt, H):
    mf, x3, h1, h2, gr = H
    t = h1.clean_text(text or "")
    nofinal = False
    if is_gpt:
        t = h1.clean_text(h2.clean_hf2_text(t))
        if _FIN not in (text or ""):
            nofinal = True
    else:
        if "</think>" not in t:
            return "none", "", nofinal
        t = t.split("</think>", 1)[1]
    t = x3.x3_normalize(t)
    lines = t.splitlines()
    best = None
    for ln in lines:
        if _AN.search(ln):
            best = _AN.split(ln, 1)[1]
    content = best.strip() if best is not None else ""
    if best is None:
        cands = [ln for ln in lines if ln.strip()]
        content = cands[-1].strip() if cands else ""
    if content == "":
        return "none", "", nofinal
    c = mf.classify(content, a1, a2)
    return (c if c != "neither" else "neither"), content, nofinal
def qd_class(text, cands, is_gpt, H, frozen=False):
    mf, x3, h1, h2, gr = H
    t = h1.clean_text(text or "")
    if is_gpt:
        t = h2.clean_hf2_text(t)
        t = h1.clean_text(t)
    if not frozen:
        t = x3.x3_normalize(t)
    c, content = gr.grade(t, cands)
    return c, (content or "")
def costs(row):
    try:
        ct = int(row.get("completion_tokens"))
    except Exception:
        ct = None
    try:
        rt = int(row.get("reasoning_tokens"))
    except Exception:
        rt = None
    try:
        at = int(row.get("answer_tokens"))
    except Exception:
        at = None
    C = max(1, ct) if ct is not None else None
    tc = row.get("think_closed", True)
    nosplit = (tc is False) or ("reasoning_tokens" not in row)
    if nosplit:
        R = C
    else:
        R = max(1, rt) if rt is not None else None
    A = max(1, at) if at is not None else None
    return C, R, A, bool(nosplit)
