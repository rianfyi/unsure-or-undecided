"""B eng legN hyps (keyspec §3; prespec §5)."""
import math
from analysis.arbn3.deriv_B.const import M25
from analysis.arbn3.deriv_B.stats import t_contrast,t_p_at,tost_p
M=M25
def _pp(R,a,b,di="lt"):
    """Per-protocol versions: fol-gated per-article LR (keyspec §3.2 N9-W; §3 N3)."""
    use=R["use"];arts=R["arts"]
    J=[];vs=[]
    for i in use:
        fa=arts[(i,a)];fb=arts[(i,b)]
        xa=fa.get("_ppLR");xb=fb.get("_ppLR")
        if xa is None or xb is None: continue
        J.append(i);vs.append(xa-xb)
    r=t_contrast(vs,direc=di);r["n"]=len(J);r["_vs"]=vs
    return r,vs
def _r(R,c,di="gt"):
    r,_=R["D"](c[0],c[1],di);return r
def equiv_hold(r):
    """≈ holds iff UB<+m and LB>-m (keyspec §3.2 N9-W; §3.5 I1)."""
    return r["ub"] is not None and r["ub"]<M and r["lb"] is not None and r["lb"]>-M
def hyps(R):
    D=R["D"];SH=R["SH"];T=R["thetas"];H={};I={}
    def G(x): return SH(x)["gate"]
    t=T["V0"]
    H["N1"]=("HOLDS" if (t["lb"] is not None and t["lb"]>M) else ("REVERSED" if (t["ub"] is not None and t["ub"]<M) else ("NOT_COMPUTABLE" if t["p"] is None else "INCONCLUSIVE")),t["p"])
    ds=[_r(R,("V0","D")),_r(R,("V0","Db"))]
    H["N2"]=rule_N([d["lb"] is not None and d["lb"]>M for d in ds],[d["ub"] is not None and d["ub"]<M for d in ds],[SH("D")["gate"],SH("Db")["gate"]],[d["p"] for d in ds])
    a=[_r(R,("D","V1"),"lt"),_r(R,("Db","V1b"),"lt")]
    pp=[_pp(R,"D","V1")[0],_pp(R,"Db","V1b")[0]]
    all4=a+pp
    if any(SH(k)["gate"]!="PASS" for k in ("V1","D","V1b","Db")): H["N3"]=("UNTESTED",1.0)
    elif all(d["ub"] is not None and d["ub"]<M for d in a) and not all(d["ub"] is not None and d["ub"]<M for d in pp):
        H["N3"]=("INCONCLUSIVE",max([d["p"] for d in all4 if d["p"] is not None] or [1.0]));I["N3cs"]=True
    else: H["N3"]=rule_N([d["ub"] is not None and d["ub"]<M for d in all4],[d["lb"] is not None and d["lb"]>M for d in a[:2]],[SH("V1")["gate"],SH("D")["gate"],SH("V1b")["gate"],SH("Db")["gate"]],[d["p"] for d in all4])
    b=[_r(R,("P","D")),_r(R,("Pb","Db"))]
    H["N4"]=rule_N([d["lb"] is not None and d["lb"]>M for d in b],[d["ub"] is not None and d["ub"]<M for d in b],[SH("P")["gate"],SH("Pb")["gate"],SH("D")["gate"],SH("Db")["gate"]],[d["p"] for d in b])
    c=[_r(R,("P","PD")),_r(R,("Pb","PDb"))]
    H["N6W"]=rule_N([d["lb"] is not None and d["lb"]>M for d in c],[d["ub"] is not None and d["ub"]<M for d in c],[SH("PD")["gate"],SH("PDb")["gate"],SH("P")["gate"],SH("Pb")["gate"]],[d["p"] for d in c])
    d=[_r(R,("P","PA")),_r(R,("Pb","PAb"))]
    H["N8W"]=rule_N([x["lb"] is not None and x["lb"]>M for x in d],[x["ub"] is not None and x["ub"]<M for x in d],[SH("PA")["gate"],SH("PAb")["gate"],SH("P")["gate"],SH("Pb")["gate"]],[x["p"] for x in d])
    e=[_r(R,("PA","PD")),_r(R,("PAb","PDb"))]
    pe=[_pp(R,"PA","PD")[0],_pp(R,"PAb","PDb")[0]]
    H["N9W"],I["N9Wcs"]=n9w(e,pe,SH)
    H["I1a"],H["I1b"]=i1(a[0],a[1],SH)
    return H,I
def n9w(e,pe,SH):
    """TOST: p = max of 8 one-sided p (wording×ITT/PP×≲@+m,≳@−m) (keyspec §3.2)."""
    cs=False
    if any(SH(k)["gate"]!="PASS" for k in ("PA","PAb","PD","PDb")): return ("UNTESTED",1.0),cs
    all4=e+pe
    tps=[]
    for r in all4:
        vs=r.get("_vs")
        p=tost_p(vs) if vs is not None else None
        tps.append(p)
    if any(p is None for p in tps): return ("NOT_COMPUTABLE",1.0),cs
    p=max(tps)
    hh=[equiv_hold(r) for r in all4]
    itth=all(equiv_hold(r) for r in e)
    rev=all(r["lb"] is not None and r["lb"]>M for r in e) or all(r["ub"] is not None and r["ub"]<-M for r in e)
    if all(hh): return ("HOLDS",p),cs
    if rev: return ("REVERSED",p),cs
    if itth: cs=True
    return ("INCONCLUSIVE",p),cs
def i1(ra,rb,SH):
    """Secondary I1 on ITT Δ(D,V1),Δ(Db,V1b) (keyspec §3.5). TOST p per wording."""
    out=[]
    for r,g in ((ra,("V1","D")),(rb,("V1b","Db"))):
        if any(SH(k)["gate"]!="PASS" for k in g): out.append(("UNTESTED",1.0));continue
        p=tost_p(r.get("_vs",[]))
        if p is None: out.append(("NOT_COMPUTABLE",1.0));continue
        if equiv_hold(r): out.append(("EQUIVALENT",p))
        elif r["ub"] is not None and r["ub"]<M: out.append(("NON-INFERIOR",p))
        elif r["ub"] is not None and r["ub"]<-M: out.append(("RULE-COSTLIER",p))
        elif r["lb"] is not None and r["lb"]>M: out.append(("DIRECTIVE-COSTLIER",p))
        else: out.append(("INCONCLUSIVE",p))
    return out[0],out[1]
def rule_N(holds,rev,gates,ps):
    if any(g!="PASS" for g in gates): return ("UNTESTED",1.0)
    if any(p is None for p in ps): return ("NOT_COMPUTABLE",1.0)
    p=max(ps)
    if all(holds): return ("HOLDS",p)
    if all(rev): return ("REVERSED",p)
    return ("INCONCLUSIVE",p)
