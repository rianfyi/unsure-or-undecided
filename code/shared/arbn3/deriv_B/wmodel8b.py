"""B finish_HF: F/QD-F/F7 + H + calls (keyspec §7-8, §10)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.wmodel7 import legn_F,legn_Hinfo,rdiv_val
from analysis.arbn3.deriv_B.hf import build_H,apply_holm,WITHHOLD
from analysis.arbn3.deriv_B.c23 import n6w23
def qd_H_labels(h,qinfo,rav,qd):
    L=[]
    wC=qinfo[(h,"prim","C")][0];wR=qinfo[(h,"prim","R")][0]
    if not rav: pass
    elif wC!=wR: L.append("R-DIVERGENT")
    if wC!=qinfo[(h,"cap2","C")][0] or wC!=qinfo[(h,"capx","C")][0]: L.append("CAP-SENSITIVE")
    for (s,rd,b,qx) in [k for k in qd if len(k)==4 and k[1]=="prim" and k[2]=="C"]:
        if (h=="N5Q" and qx in ("CRQ1-DA1","CRQ2-DA2")) or (h=="N5Q_N" and qx in ("CRQ1-DA1","CRQ2-DA2")) or (h=="N6Q" and qx=="P1-PDQ1"):
            if isinstance(qd[(s,rd,b,qx)],dict) and qd[(s,rd,b,qx)].get("discord"): L.append("DISCORD");break
    return sorted(set(L))
def finish_HF(o,base,reg,M,minfo,st,L,qd,qinfo,legs,elig,rav,frozen120b,emit_qd=True,legqres=None):
    hs=["N1","N2","N3","N4","N6W","N8W","N9W"]
    if L is not None:
        legn_F(o,L["bun"],L["unsolv"],L["cohort"],rav,L["W"])
        info=legn_Hinfo(L["Lg"],L["W"],L["bun"],L["unsolv"],L["cohort"],L["comps"],L["denoms"],rav,(M=="qwen"),L["capinfo"])
    else:
        info={}
        for h in hs:
            info[h]={"rule":None,"p":None,"verdict":"NOT_RUN","partial":True}
    from analysis.arbn3.deriv_B.wmodel8c import c23rules,qdH,qdF,h6etc,etcoreH,calls
    c23rules(o,info,L,rav);hs+=["N6W23","N6W70"]
    if qd is not None and emit_qd:
        qdH(o,info,qd,qinfo,rav);hs+=["N5Q","N5Q_N","N6Q"]
        qdF(o,qd,qinfo,rav)
    elif qd is not None:
        if emit_qd: qdF(o,qd,qinfo,rav)
        for h in ("N5Q","N5Q_N","N6Q"):
            info[h]={"rule":None,"p":None,"verdict":"NOT_RUN","partial":True}
        hs+=["N5Q","N5Q_N","N6Q"]
    h6=h6etc(o,info,st,rav,legqres)
    if h6 is not None: hs+=[h6]
    hs+=[etcoreH(o,info,st,legqres)]
    H=build_H(hs,info)
    apply_holm(H,[h for h in ["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"] if h in H and not info.get(h,{}).get("partial")])
    for h,v in H.items(): o[f"H.{h}"]=v
    calls(o,reg,M,legs,rav)
