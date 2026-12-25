"""B H/F leaves: labels, cascade, Holm (keyspec §7)."""
from analysis.arbn3.deriv_B.verdicts import holm as vholm
WITHHOLD={"CAP-SENSITIVE","UNSTABLE","UNSOLVABLE","COMPLIANCE-SENSITIVE","COHORT-UNSTABLE","R-DIVERGENT","DENOMINATOR-SENSITIVE"}
LEGN_H=["N1","N2","N3","N4","N6W","N8W","N9W"]
def legn_labels(h,W,unsolv,cohort,comps,denoms,rdiv,qwen,capinfo):
    """W[(s,rd,b)]=word. Labels sorted §7 words (keyspec §7)."""
    L=[]
    wc=lambda rd,b="C":W.get(("all",rd,b),{}).get(h)
    if wc("prim")!=wc("cap2") or wc("prim")!=wc("capx"): L.append("CAP-SENSITIVE")
    if h in ("N1","N2","N3","N4","N6W","N8W","N9W"):
        if W.get(("all","prim","C"),{}).get(h)!=W.get(("sens","prim","C"),{}).get(h): L.append("UNSTABLE")
    if unsolv and h in LEGN_H+["N6W23","N6W70"]: L.append("UNSOLVABLE")
    if comps.get(h): L.append("COMPLIANCE-SENSITIVE")
    if h=="N6W" and cohort: L.append("COHORT-UNSTABLE")
    if rdiv.get(h) is True: L.append("R-DIVERGENT")
    if denoms.get(h): L.append("DENOMINATOR-SENSITIVE")
    if capinfo.get("matcher"): L.append("matcher-limited")
    if capinfo.get("abstain"): L.append("abstaining")
    if "CAP-SENSITIVE" not in L and capinfo.get("bounds"): L.append("BOUNDS")
    if qwen and h in ("N1","N2","N3","N4"): L.append("RE-MEASURED")
    return sorted(L)
def build_H(hs,info):
    """hs: list; info[h]: {rule,p,omitted,labels,hold0,rev0,rdiv,partial}. Applies cascade (keyspec §7). Non-run hyps -> partial {rule,p,verdict,holm}."""
    H={}
    for h in hs:
        d=info.get(h,{})
        if d.get("partial"):
            H[h]={"rule":d.get("rule"),"p":d.get("p"),"verdict":d.get("verdict"),"holm":None}
            continue
        H[h]={"rule":d.get("rule"),"p":d.get("p"),"verdict":d.get("rule"),"omitted":bool(d.get("omitted",False)),"labels":sorted(d.get("labels",[])),"hold":bool(d.get("hold0",False)),"rev":bool(d.get("rev0",False)),"holm":None,"quoted":False,"rdiv":d.get("rdiv",False)}
    for h in hs:
        if info.get(h,{}).get("partial"): continue
        if H[h]["omitted"] and H[h]["verdict"] is None: H[h]["verdict"]="NOT_RUN"
        if info.get(h,{}).get("notrun"): H[h]["verdict"]="NOT_RUN"
    n1=H.get("N1",{})
    if n1.get("hold")!=True:
        for k in ("N2","N3","N4","N6W","N6W23","N6W70","N8W","N9W"):
            if k in H and not info.get(k,{}).get("partial") and H[k]["verdict"] not in ("NOT_RUN",): H[k]["verdict"]="NOT_APPLICABLE"
    elif H.get("N2",{}).get("hold")!=True:
        for k in ("N3","N4","N6W","N6W23","N6W70","N8W","N9W"):
            if k in H and not info.get(k,{}).get("partial") and H[k]["verdict"] not in ("NOT_RUN",):
                H[k]["hold"]=False;H[k]["rev"]=False
                if "CASCADE-BLOCKED" not in H[k]["labels"]: H[k]["labels"].append("CASCADE-BLOCKED")
                H[k]["labels"]=sorted(H[k]["labels"])
    for h in hs:
        if info.get(h,{}).get("partial"): continue
        if H[h]["verdict"]=="NOT_APPLICABLE": H[h]["hold"]=False;H[h]["rev"]=False
    return H
def apply_holm(H,hlist):
    ps={h:(H[h]["p"] if H[h]["p"] is not None else 1.0) for h in hlist if not H[h]["omitted"]}
    rej=vholm(ps,len(ps)) if ps else {}
    for h in hlist:
        if H[h]["omitted"]:
            H[h]["holm"]=None;H[h]["quoted"]=False;continue
        H[h]["holm"]=bool(rej.get(h,False))
        H[h]["quoted"]=bool(rej.get(h,False) and H[h]["hold"])
    return H
