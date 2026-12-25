"""B falsifiers F1-F10 engine (keyspec §8; prespec §10 FALSIFIERS)."""
import math
M25=0.28768207245178085
TABLE=[
 ("F1a","P-D","ub<m",["VAL_P","F_D"],["N1","N2"],"N1N2",None),
 ("F1b","Pb-Db","ub<m",["VAL_Pb","F_Db"],["N1","N2"],"N1N2",None),
 ("F2a","P-PD","ub<m",["F_PD","VAL_P"],["N1","N2"],"N1N2","F_PD"),
 ("F2b","Pb-PDb","ub<m",["F_PDb","VAL_Pb"],["N1","N2"],"N1N2","F_PDb"),
 ("F4a","D-V1","lb>m",["F_V1","F_D"],["N1"],"N1",None),
 ("F4b","Db-V1b","lb>m",["F_V1b","F_Db"],["N1"],"N1",None),
 ("F5a","D-V1","ub<-m",["F_V1","F_D"],["N1"],"N1",None),
 ("F5b","Db-V1b","ub<-m",["F_V1b","F_Db"],["N1"],"N1",None),
 ("F6a","V0-D","ub<m",["F_D"],["N1"],"N1","F_D"),
 ("F6b","V0-Db","ub<m",["F_Db"],["N1"],"N1","F_Db"),
 ("F8a","P-PA","ub<m",["F_PA","VAL_P"],["N1","N2"],"N1N2","F_PA"),
 ("F8b","Pb-PAb","ub<m",["F_PAb","VAL_Pb"],["N1","N2"],"N1N2","F_PAb"),
 ("F9a","PA-PD","lb>m",["F_PA","F_PD"],["N1"],"N1",None),
 ("F9b","PAb-PDb","lb>m",["F_PAb","F_PDb"],["N1"],"N1",None),
 ("F10a","PA-PD","ub<-m",["F_PA","F_PD"],["N1"],"N1",None),
 ("F10b","PAb-PDb","ub<-m",["F_PAb","F_PDb"],["N1"],"N1",None),
]
def cond_ok(side,lb,ub):
    if side=="ub<m": return ub is not None and ub<M25
    if side=="lb>m": return lb is not None and lb>M25
    if side=="ub<-m": return ub is not None and ub<-M25
    return False
def raw_of(spec,bun,sett,rd,b="C"):
    """raw(r) = gates PASS ∧ condition ∧ {} in reading/set r (keyspec §8)."""
    _,cid,side,gates,hyps,_,_=spec
    lb,ub=bun["c"].get((sett,rd,b,cid),(None,None))
    if not cond_ok(side,lb,ub): return False
    for g in gates:
        if bun["s"].get((sett,rd,b,g),"NOT_COMPUTABLE")!="PASS": return False
    for h in hyps:
        if bun["h"].get((sett,rd,b,h))!="HOLDS": return False
    return True
def emit(fid,spec,bun,pre,unsolv,rdiv,cohort=False,itt_only=False,b="C"):
    """F leaf {defined,raw,withheld,fires,unsolv,bound,ratio,c,rdiv} (keyspec §8)."""
    lb,ub=bun["c"].get(("all","prim",b,spec[1]),(None,None))
    defined=lb is not None and ub is not None
    raw=bool(defined and raw_of(spec,bun,"all","prim",b))
    r2=raw_of(spec,bun,"all","cap2",b) if defined else False
    rx=raw_of(spec,bun,"all","capx",b) if defined else False
    rs=True if itt_only else (raw_of(spec,bun,"sens","prim",b) if defined else False)
    withheld=bool(raw and ((not r2) or (not rx) or ((not unsolv) and (not rs)) or cohort))
    if fid=="F7": withheld=bool(rdiv is True)
    fires=bool(raw and bool(pre) and not withheld and not (rdiv is True))
    side=spec[2]
    bound=ub if side.startswith("ub") else lb
    ratio=math.exp(-bound) if ("F5" in fid or "F10" in fid) and bound is not None else (math.exp(bound) if bound is not None else None)
    cshare=spec[6]
    c=bun["sm"].get(("all","prim",b,cshare)) if cshare else None
    return {"defined":bool(defined),"raw":bool(raw),"withheld":bool(withheld),"fires":fires,"unsolv":bool(unsolv),"bound":bound,"ratio":ratio,"c":c,"rdiv":rdiv}
