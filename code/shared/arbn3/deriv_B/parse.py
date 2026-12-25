"""B §2 text->class."""
import re, sys, os
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if False else None
def _load():
    import importlib.util as u
    def ld(name,path):
        s=u.spec_from_file_location(name,path);m=u.module_from_spec(s);s.loader.exec_module(m);return m
    return ld
ANS_RE=re.compile(r"ANSWER\s*:",re.IGNORECASE)
def parse_legn(text,a1,a2,gptoss,classify,clean_text,clean_hf2,x3):
    t=clean_text(text or "")
    nofinal=False
    if gptoss:
        t=clean_text(clean_hf2(t))
        if "<|channel|>final<|message|>" not in (text or ""):
            nofinal=True
    else:
        if "</think>" not in t: return "none","",nofinal
        t=t.split("</think>",1)[1]
    t=x3(t)
    lines=t.splitlines()
    cands=[i for i,l in enumerate(lines) if ANS_RE.search(l)]
    if cands:
        content=ANS_RE.split(lines[cands[-1]],1)[1].strip()
    else:
        ne=[l.strip() for l in lines if l.strip()]
        content=ne[-1] if ne else ""
    if content=="": return "none","",nofinal
    return classify(content,a1,a2),content,nofinal
def last_final_line(t):
    lines=t.splitlines()
    idx=[i for i,l in enumerate(lines) if ANS_RE.search(l)]
    if idx: return ANS_RE.split(lines[idx[-1]],1)[1].strip()
    ne=[l.strip() for l in lines if l.strip()]
    return ne[-1] if ne else ""
def parse_qd(text,cands,gptoss,clean_text,clean_hf2,x3,grade):
    t=clean_text(text or "")
    if gptoss: t=clean_hf2(t)
    cls,content=grade(x3(t),cands)
    if cls is None: cls=""
    return cls,content or ""
def parse_stored(text,cands,gptoss,clean_text,clean_hf2,grade):
    t=clean_text(text or "")
    if gptoss: t=clean_hf2(t)
    cls,content=grade(t,cands)
    if cls is None: cls=""
    return cls,content or ""
