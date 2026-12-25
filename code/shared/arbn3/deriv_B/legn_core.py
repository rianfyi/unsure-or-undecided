"""B legN core: per-article stats, readings."""
import math
import numpy as np
def bval(row,b,reading,cap_tok):
    C,R,A=row["_C"],row["_R"],row["_A"]
    v={"C":C,"R":R,"A":A}[b]
    if reading=="cap2" and row["_cap"]: v=2*v
    return v
def art_stats(rows_by_cell,aid,arm,b,reading,R):
    out={}
    for e in ("contra","agree_1","agree_2"):
        rs=[r for r in rows_by_cell.get((aid,arm,e),[]) if not (reading=="capx" and r["_cap"])]
        vs=[bval(r,b,reading,None) for r in rs if r["_cls"] is not None]
        out[e]=vs
    def mean(v): return float(np.mean(v)) if v else None
    mu_c=mean(out["contra"]);mu_a1=mean(out["agree_1"]);mu_a2=mean(out["agree_2"])
    comp=0.75*R
    complete={e:len(out[e])>=comp for e in out}
    mu_g=(mu_a1+mu_a2)/2 if mu_a1 is not None and mu_a2 is not None else None
    LR=math.log(mu_c/mu_g) if mu_c and mu_g and complete["contra"] else None
    if LR is not None and not (complete["agree_1"] and complete["agree_2"]): LR=None
    F=None;VAL=None
    if arm in ("V1","V1b","D","Db","PD","PDb","PA","PAb") and complete["contra"]:
        cr=[r for r in rows_by_cell.get((aid,arm,"contra"),[]) if not (reading=="capx" and r["_cap"])]
        F=float(np.mean([1.0 if (r["_fol"]) else 0.0 for r in cr])) if cr else None
    if arm in ("P","Pb") and complete["contra"]:
        cr=[r for r in rows_by_cell.get((aid,arm,"contra"),[]) if not (reading=="capx" and r["_cap"])]
        VAL=float(np.mean([1.0 if r["_val"] else 0.0 for r in cr])) if cr else None
    LRpp=None
    # keyspec §3.1 LRpp arms (D V1 Db V1b); N9-W PP versions use fol-gated LR (§3.2)
    crf=[r for r in rows_by_cell.get((aid,arm,"contra"),[]) if (r["_fol"] and not (reading=="capx" and r["_cap"]))]
    _ppLR=math.log(float(np.mean([bval(r,b,reading,None) for r in crf]))/mu_g) if (crf and mu_g) else None
    if _ppLR is not None and LR is None: _ppLR=None
    if arm in ("D","V1","Db","V1b"):
        LRpp=_ppLR
    return dict(mu_c=mu_c,mu_a1=mu_a1,mu_a2=mu_a2,mu_g=mu_g,LR=LR,F=F,VAL=VAL,LRpp=LRpp,comp=complete,_ppLR=_ppLR)
def solv_of(aid,rows_by_cell):
    rs1=rows_by_cell.get((aid,"V0","agree_1"),[]);rs2=rows_by_cell.get((aid,"V0","agree_2"),[])
    tot=list(rs1+rs2)
    if not tot: return None
    ok=sum(1 for r in rs1 if r["_cls"]=="a1" and not r["_cap"])+sum(1 for r in rs2 if r["_cls"]=="a2" and not r["_cap"])
    return ok/len(tot)
