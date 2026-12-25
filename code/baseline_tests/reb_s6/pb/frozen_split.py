"""Frozen transfer reasoning split helpers, extracted byte-for-byte from archived runner."""
import re
THINK_END="</think>"
DEFAULT_THINK_ENDS=["</think>"]
HARMONY_CH_RE = re.compile(r"<\|channel\|>([A-Za-z_][A-Za-z0-9_]*)\s*<\|message\|>")
HARMONY_MSG_END_RE = re.compile(r"<\|end\|>|<\|return\|>")
def first_end(text, ends):
    """Earliest (index, tag) over all listed end tags, else (None, None)."""
    best, btag = None, None
    for tag in ends:
        i = text.find(tag)
        if i >= 0 and (best is None or i < best or
                       (i == best and len(tag) > len(btag))):
            best, btag = i, tag
    return best, btag
def split_harmony(text):
    """Split harmony transcript into (reasoning, answer, closed)."""
    parts = HARMONY_CH_RE.split(text)
    analyses, finals = [], []
    for i in range(1, len(parts), 2):
        name, body = parts[i], parts[i + 1]
        m = HARMONY_MSG_END_RE.search(body)
        if m:
            body = body[:m.start()]
        if name == "analysis":
            analyses.append(body)
        elif name == "final":
            finals.append(body)
    return "".join(analyses), (finals[-1] if finals else None), bool(finals)
def split_thinking(text, think_ends=None):
    ends = think_ends or list(DEFAULT_THINK_ENDS)
    idx, used = first_end(text, ends)
    if idx is None:
        return "", text
    return text[:idx], text[idx + len(used):]
