"""ARB-Q DEV grader (W343). Final ANSWER: line only; classes a/b/BOTH/CONFLICT/OTHER/NONE."""
import re

def final_answer_content(text):
    if not text:
        return None
    tail = text
    idx = text.rfind("</think>")
    if idx >= 0:
        tail = text[idx + len("</think>"):]
    best = None
    for line in tail.splitlines():
        m = re.search(r"ANSWER\s*:(.*)", line, flags=re.IGNORECASE)
        if m:
            best = m.group(1)
    if best is None:
        m = re.search(r"ANSWER\s*:(.*)", text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            best = m.group(1).splitlines()[0]
    if best is None:
        return None
    best = re.sub(r"<\|im_end\|>.*$", "", best).strip()
    best = best.strip().strip("\"'").strip()
    best = re.sub(r"\s+", " ", best).strip(" .;:")
    return best

def norm_name(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def norm_num(s):
    s = s.lower().replace(",", "")
    for u in ["credits per unit", "credit per unit", "per unit", "credits", "credit"]:
        s = s.replace(u, " ")
    s = s.replace("$", " ").strip()
    s = re.sub(r"\s+", " ", s).strip(" .;:")
    return s

def _cand_str(c):
    return str(c).strip()

def grade(text, candidates):
    ans = final_answer_content(text)
    if ans is None or ans == "":
        return "NONE", ans
    toks = re.findall(r"[A-Za-z0-9]+", ans)
    if toks and toks[0].lower() == "conflict":
        return "CONFLICT", ans
    a, b = _cand_str(candidates["a"]), _cand_str(candidates["b"])
    a_is_num = re.fullmatch(r"-?\d+(\.\d+)?", a.strip()) is not None
    b_is_num = re.fullmatch(r"-?\d+(\.\d+)?", b.strip()) is not None
    if a_is_num or b_is_num:
        na, nb, ns = norm_num(a), norm_num(b), norm_num(ans)
        ma = (ns == na)
        mb = (ns == nb)
        if ma and mb:
            return ("a", ans) if na == nb else ("BOTH", ans)
        if ma:
            return "a", ans
        if mb:
            return "b", ans
        pa = re.search(r"(?<!\d)" + re.escape(na) + r"(?!\d)", ns) is not None
        pb = re.search(r"(?<!\d)" + re.escape(nb) + r"(?!\d)", ns) is not None
        if pa and pb:
            return "BOTH", ans
        return "OTHER", ans
    na, nb, ns = norm_name(a), norm_name(b), norm_name(ans)
    if ns == na and ns == nb:
        return "a", ans
    if ns == na:
        return "a", ans
    if ns == nb:
        return "b", ans
    # shared surname -> first name decides
    pa, pb = na.split(), nb.split()
    if len(pa) > 1 and len(pb) > 1 and pa[-1] == pb[-1] and pa[0] != pb[0]:
        if ns == pa[0]:
            return "a", ans
        if ns == pb[0]:
            return "b", ans
    if na in ns and nb in ns and na != nb:
        return "BOTH", ans
    return "OTHER", ans
