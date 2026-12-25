"""B grade rows."""
import re
ANS=re.compile(r"ANSWER\s*:",re.IGNORECASE)
def grade_legn(r,t,gpt,clf,h1,h2,x3):
    tx=r.get("text") or ""
    t0=h1.clean_text(tx)
    nf=False
    if gpt:
        t0=h1.clean_text(h2.clean_hf2_text(t0))
        if "<|channel|>final<|message|>" not in tx: nf=True
    else:
        if "</think>" not in t0: return "none","",False
        t0=t0.split("</think>",1)[1]
    t0=x3.x3_normalize(t0)
    ls=t0.splitlines()
    ix=[i for i,l in enumerate(ls) if ANS.search(l)]
    if ix: ct=ANS.split(ls[ix[-1]],1)[1].strip()
    else:
        ne=[l.strip() for l in ls if l.strip()];ct=ne[-1] if ne else ""
    if ct=="": return "none","",nf
    m=t.get("meta",{})
    return clf.classify(ct,m.get("a1",""),m.get("a2","")),ct,nf
def grade_qd(r,t,gpt,h1,h2,x3,gr):
    tx=r.get("text") or ""
    t0=h1.clean_text(tx)
    if gpt: t0=h2.clean_hf2_text(t0)
    c=t.get("meta",{}).get("candidates",{"a":"a","b":"b"})
    cls,ct=gr.grade(x3.x3_normalize(t0),c)
    return (cls or ""),ct or ""
def grade_stored(r,t,gpt,h1,h2,gr):
    tx=r.get("text") or ""
    t0=h1.clean_text(tx)
    if gpt: t0=h2.clean_hf2_text(t0)
    c=t.get("meta",{}).get("candidates",{"a":"a","b":"b"})
    cls,ct=gr.grade(t0,c)
    return (cls or ""),ct or ""
