"""B emit_all: orchestration + H/F + calls + rav (keyspec §7-10)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.wmodel8a import ctx_R,do_legn,do_qd
from analysis.arbn3.deriv_B.wmodel4 import elig_M
from analysis.arbn3.deriv_B.k10 import k10_status
def emit_all(base,reg,runs,M,minfo,o,st,tsk,outdir,gpt,mods):
    ctx={"R_legN":minfo["tags"]["legN"]["R"] if "legN" in minfo["tags"] else 4,"R_c23":minfo["tags"]["c23"]["R"] if "c23" in minfo["tags"] else 4}
    rav,_=k10_status(M,base,st.get("stored"))
    rav=bool(rav)
    L=do_legn(o,M,st,tsk,ctx) if "legN" in st else None
    frozen120b=None;legqres=None
    if M=="gptoss120b" and "legq" in st:
        from analysis.arbn3.deriv_B.legq_block import emit_legq
        legqres=emit_legq(o,base,M,st,tsk,outdir,mods)
        frozen120b=legqres["B"]
    elig=elig_M(base,reg,M,frozen120b)
    qd=None;qinfo=None
    emit_qd_flag=("qd" in st)
    if emit_qd_flag or (M=="gptoss120b" and "legq" in st):
        qd,qinfo=do_qd(o,base,reg,M,st,tsk,elig)
    for tag in st:
        o[f"S0.{M}.{tag}"]=s0_of(reg,minfo,tsk,M,tag)
    legs=None
    if "legs" in st:
        from analysis.arbn3.deriv_B.wmodel5 import emit_legs
        from analysis.arbn3.deriv_B.emit_sworld import emit_sworld
        legs=emit_legs(o,M,st,tsk,reg,minfo["tags"]["legs"].get("R",1))
        emit_sworld(o,st["legs"],tsk["legs"])
    if "legq" in st and M!="gptoss120b":
        pass
    from analysis.arbn3.deriv_B.wmodel8b import finish_HF
    finish_HF(o,base,reg,M,minfo,st,L,qd,qinfo,legs,elig,rav,frozen120b,emit_qd=emit_qd_flag,legqres=legqres)
    if not rav:
        apply_rav(o)
    return o
def s0_of(reg,minfo,tsk,M,tag):
    """S0 per model+tag from s0.new jobs (keyspec §12)."""
    import os
    stems=set(os.path.splitext(os.path.basename(p))[0] for p in minfo["tags"][tag].get("task_files",[]))
    n=0
    for j,b_,R,nn in reg.get("s0",{}).get("new",[]):
        if j in stems: n+=R*nn
    if n==0: n=len(tsk.get(tag,{}))
    return {"n_pairs":n,"n_recur":0,"recur":[]}
def apply_rav(o):
    """R basis omitted (keyspec §2 K10). Null R-basis value leaves, keep names."""
    import re
    for k in list(o):
        if k.startswith(("H.","F.","R.","in.","S0.","S.CORE","S.calls","S.panel","Q.elig","LQ.frozen","LQ.ETcore","H.ETcore")): continue
        if re.search(r"\.R(\.|$)",k):
            v=o[k]
            if isinstance(v,dict): o[k]={kk:(None if isinstance(vv,(float,int)) and not isinstance(vv,bool) else vv) for kk,vv in v.items()}
            elif isinstance(v,(float,int)) and not isinstance(v,bool): o[k]=None
