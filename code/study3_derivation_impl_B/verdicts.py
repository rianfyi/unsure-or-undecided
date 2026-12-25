"""B verdicts: cascade, holm, families, headline, falsifiers."""
from analysis.arbn3.deriv_B.const import M25
ORDER=["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"]
def holm(ps,m):
    items=sorted(ps.items(),key=lambda kv:(kv[1] if kv[1] is not None else 1.0,ORDER.index(kv[0]) if kv[0] in ORDER else 99))
    rej={};ok=True
    for i,(h,p) in enumerate(items,1):
        p0=1.0 if p is None else p
        r=bool(p0<0.025/(m-i+1) and ok)
        rej[h]=r
        if not r: ok=False
    return rej
def cascade(h):
    v=dict(h)
    if h.get("N1",{}).get("hold")!=True:
        for k in ["N2","N3","N4","N6W","N6W23","N6W70","N8W","N9W"]:
            if k in v: v[k]["verdict"]="NOT_APPLICABLE"
    elif h.get("N2",{}).get("hold")!=True:
        for k in ["N3","N4","N6W","N6W23","N6W70","N8W","N9W"]:
            if k in v:
                v[k]["verdict"]=v[k].get("verdict","INCONCLUSIVE")
                v[k]["hold"]=False;v[k]["rev"]=False
                if "CASCADE-BLOCKED" not in v[k].get("labels",[]): v[k].setdefault("labels",[]).append("CASCADE-BLOCKED")
    return v
def family_verdict(hs,fires):
    H=["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"]
    hs={k:v for k,v in hs.items() if k in H}
    rev=lambda k: hs.get(k,{}).get("rev")==True
    hold=lambda k: hs.get(k,{}).get("hold")==True
    if rev("N1"): return "CONTRADICTED","N1"
    if hold("N1") and rev("N2"): return "CONTRADICTED","N2"
    if hold("N1") and hold("N2") and any(rev(k) for k in ["N3","N4","N6W","N8W"]): return "CONTRADICTED","N3/N4/N6W/N8W"
    if hold("N1") and hold("N2") and rev("N9W"): return "CONTRADICTED","N9W"
    if rev("N5Q") or rev("N6Q"): return "CONTRADICTED","N5Q/N6Q"
    if fires: return "CONTRADICTED","F5"
    if all(hold(k) for k in H if k in hs): return "SUPPORTED",""
    return "NOT SUPPORTED",""
