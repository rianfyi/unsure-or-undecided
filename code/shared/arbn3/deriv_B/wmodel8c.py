"""B helpers C: c23-H, QD-H/F, H6/ETcore-H, F7, calls (keyspec §7-8, §10)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.hf import WITHHOLD
from analysis.arbn3.deriv_B.c23 import n6w23,n6w70,_mk,_sh
def c23rules(o,info,L,rav):
    if L is None or L.get("C23") is None:
        for h in ("N6W23","N6W70"):
            info[h]={"rule":None,"p":None,"verdict":"NOT_RUN","partial":True}
        return
    C=L["C23"];Lg=L["Lg"];unsolv=L["unsolv"]
    w23={};w70={}
    for b in ("C","R"):
        for rd in ("prim","cap2","capx"):
            w23[(rd,b)]=n6w23(C["R"][(rd,b)])
    rl,p=w23[("prim","C")]
    lab=[]
    if rav and (w23[("prim","C")][0]!=w23[("prim","R")][0]): lab.append("R-DIVERGENT")
    if rl!=w23[("cap2","C")][0] or rl!=w23[("capx","C")][0]: lab.append("CAP-SENSITIVE")
    if unsolv: lab.append("UNSOLVABLE")
    rd=("R n/a" if not rav else (w23[("prim","C")][0]!=w23[("prim","R")][0]))
    info["N6W23"]={"rule":rl,"p":F(p),"omitted":False,"labels":sorted(set(lab)),"hold0":bool(rl=="HOLDS" and not (set(lab)&WITHHOLD)),"rev0":bool(rl=="REVERSED" and not (set(lab)&WITHHOLD)),"rdiv":rd}
    arts={};use=[]
    for b_rd in (("prim","C"),):
        rd,b=b_rd
        for (a,x),v in Lg["R"][("all",rd,b)]["arts"].items():
            if x in ("P","PD"): arts[(a,x)]=v
        use.extend([a for a in Lg["aids"]])
        for (a,x),v in C["R"][(rd,b)]["arts"].items():
            if x in ("P","PD"): arts[(f"Q{a}",x)]=v;use.append(f"Q{a}")
    w70={}; 
    for b in ("C","R"):
        for rd in ("prim","cap2","capx"):
            aa={};uu=[]
            for (a,x),v in Lg["R"][("all",rd,b)]["arts"].items():
                if x in ("P","PD"): aa[(a,x)]=v
            uu.extend([a for a in Lg["aids"]])
            for (a,x),v in C["R"][(rd,b)]["arts"].items():
                if x in ("P","PD"): aa[(f"Q{a}",x)]=v;uu.append(f"Q{a}")
            w70[(rd,b)]=n6w70(aa,uu)
    rl,p=w70[("prim","C")]
    lab=[]
    if rav and (w70[("prim","C")][0]!=w70[("prim","R")][0]): lab.append("R-DIVERGENT")
    if rl!=w70[("cap2","C")][0] or rl!=w70[("capx","C")][0]: lab.append("CAP-SENSITIVE")
    if unsolv: lab.append("UNSOLVABLE")
    rd=("R n/a" if not rav else (w70[("prim","C")][0]!=w70[("prim","R")][0]))
    info["N6W70"]={"rule":rl,"p":F(p),"omitted":False,"labels":sorted(set(lab)),"hold0":bool(rl=="HOLDS" and not (set(lab)&WITHHOLD)),"rev0":bool(rl=="REVERSED" and not (set(lab)&WITHHOLD)),"rdiv":rd}
def qdH(o,info,qd,machinery,rav):
    from analysis.arbn3.deriv_B.wmodel8b import qd_H_labels
    qdinfo,F2Q,F3=machinery
    for h in ("N5Q","N5Q_N","N6Q"):
        rl,p=qdinfo[(h,"prim","C")]
        lab=qd_H_labels(h,qdinfo,rav,qd)
        rd=("R n/a" if not rav else (qdinfo[(h,"prim","C")][0]!=qdinfo[(h,"prim","R")][0]))
        if rd is True: lab=sorted(set(lab)|{"R-DIVERGENT"})
        info[h]={"rule":rl,"p":F(p),"omitted":False,"labels":lab,"hold0":bool(rl=="HOLDS" and not (set(lab)&WITHHOLD)),"rev0":bool(rl=="REVERSED" and not (set(lab)&WITHHOLD)),"rdiv":rd}
def qdF(o,qd,machinery,rav):
    from analysis.arbn3.deriv_B.const import M25
    qdinfo,F2Q,F3=machinery
    if F2Q is None: return
    cR=qd.get(("N","prim","R","P1-PDQ1"),{}) or {}
    rawR=bool(cR.get("ub") is not None and cR["ub"]<M25 and qd.get(("N","prim","R","F_PDQ1"),{}).get("gate")=="PASS" and qd.get(("N","prim","R","VAL_P1"),{}).get("gate")=="PASS")
    F2Q["rdiv"]=("R n/a" if not rav else bool(F2Q.get("raw")!=rawR))
    if F2Q["rdiv"] is True: F2Q["withheld"]=True;F2Q["fires"]=False
    o["F.F2Q"]=F2Q
    for (s,w),v in (F3 or {}).items():
        c=qd.get((s,"prim","R",f"CRQ{w}-DA{w}"),{}) or {}
        rR=bool(c.get("lb") is not None and c["lb"]>M25 and qd.get((s,"prim","R",f"F_CRQ{w}"),{}).get("gate")=="PASS" and qd.get((s,"prim","R",f"F_DA{w}"),{}).get("gate")=="PASS")
        v["rdiv"]=("R n/a" if not rav else bool(v.get("raw")!=rR))
        if v["rdiv"] is True: v["withheld"]=True;v["fires"]=False
        o[f"F.F3.{s}.{w}"]=v
def h6etc(o,info,st,rav,legqres=None):
    """H.H6.R2/R3 Tb leaves (C/R) + H6 H-form (partial, computed rule/p) + F7.R2/R3 (admitted model only)."""
    from analysis.arbn3.deriv_B.const import M25
    if "legq" not in st:
        return None
    r2c=o.get("LQ.H6.R2.C",{});r3c=o.get("LQ.H6.R3.C",{})
    r2r=o.get("LQ.H6.R2.R",{});r3r=o.get("LQ.H6.R3.R",{})
    hC=bool(r2c.get("hold") and r3c.get("hold"));hR=bool(r2r.get("hold") and r3r.get("hold"))
    vC=bool(r2c.get("rev") and r3c.get("rev"))
    p=max([x for x in (r2c.get("p"),r3c.get("p")) if x is not None] or [1.0])
    if (r2c.get("p") is None and r3c.get("p") is None) or (r2c.get("theta") is None and r3c.get("theta") is None): rule="NOT_COMPUTABLE"
    elif hC: rule="HOLDS"
    elif vC: rule="REVERSED"
    else: rule="INCONCLUSIVE"
    lab=[]
    if r2c.get("discord") or r3c.get("discord"): lab.append("DISCORD")
    rd=("R n/a" if not rav else bool(hC!=hR))
    if rd is True:
        lab.append("R-DIVERGENT");rule="INCONCLUSIVE" if rule=="HOLDS" else rule
    for k in ("R2","R3"):
        for b in ("C","R"):
            t=o.get(f"LQ.H6.{k}.{b}",{})
            o[f"H.H6.{k}.{b}"]={"theta":F(t.get("theta")),"G1":F(t.get("G1")),"G2":F(t.get("G2")),"G3":F(t.get("G3")),"n":t.get("n"),"miss":t.get("miss"),"lb":F(t.get("lb")),"ub":F(t.get("ub")),"p":F(t.get("p")),"hold":bool(t.get("hold")),"hold_b":bool(t.get("hold_b")),"discord":bool(t.get("discord")),"deg":t.get("deg")}
    info["H6"]={"rule":rule,"p":F(p),"verdict":rule,"partial":True}
    for k in ("R2","R3"):
        t=o.get(f"LQ.H6.{k}.C",{})
        ub=t.get("ub")
        defined=ub is not None
        raw=bool(defined and ub<M25)
        tr=o.get(f"LQ.H6.{k}.R",{})
        ubR=tr.get("ub")
        rawR=bool(ubR is not None and ubR<M25)
        rdiv=("R n/a" if not rav else bool(raw!=rawR))
        withheld=bool(rdiv is True)
        fires=bool(raw and not withheld)
        o[f"F.F7.{k}"]={"defined":bool(defined),"raw":raw,"withheld":withheld,"fires":fires,"unsolv":False,"bound":ub,"ratio":__import__("math").exp(ub) if ub is not None else None,"c":None,"rdiv":rdiv}
    return "H6"
def etcoreH(o,info,st,legqres):
    """H.ETcore H-form: full when legq ran (computed rule/p), else partial NOT_RUN."""
    if "legq" in st and legqres is not None:
        ps,p,rule=legqres.get("etcore",(None,None,None))
        p=F(p) if p is not None else None
        hold=bool(rule=="HOLDS")
        info["ETcore"]={"rule":rule,"p":p,"verdict":rule,"omitted":False,"labels":[],"hold0":hold,"rev0":False,"holm":None,"quoted":False,"rdiv":False}
        return "ETcore"
    info["ETcore"]={"rule":None,"p":None,"verdict":"NOT_RUN","partial":True}
    return "ETcore"
def calls(o,reg,M,legs,rav):
    if legs is None: return
    q=reg.get("qualification",{})
    core=(legs or {}).get("CORE",{})
    qs=bool(core.get("rule")=="HOLDS")
    o["S.calls"]={"et3":q.get("et3"),"guard":q.get("guard"),"qual_qwen":q.get("anchor"),"qual_gptoss20b":q.get("gptoss20b"),"qual_gptoss120b":q.get("gptoss120b"),"GO":bool(q.get("anchor")=="GO"),"qualified_safe":qs,"norebuild":False,"runav":bool(rav)}
