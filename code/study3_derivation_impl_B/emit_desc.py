"""B desc/pf10/nb (keyspec §9)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.const import M25
def emit_desc(o,Lg,byc):
    """excess/removed single per arm (C basis); removed.V0 = 0 (keyspec §9)."""
    R=Lg["R"][("all","prim","C")]
    arts=R["arts"];use=R["use"]
    Jx={}
    for x in ("V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"):
        Jx[x]=[a for a in use if arts[(a,x)]["LR"] is not None]
    ab=arts
    for x in Jx:
        ex=[ab[(a,x)]["mu_c"]-ab[(a,x)]["mu_g"] for a in Jx[x] if ab[(a,x)]["mu_c"] is not None and ab[(a,x)]["mu_g"] is not None]
        o[f"N.desc.excess.{x}"]=F(float(np.mean(ex))) if ex else None
    E0=[ab[(a,"V0")]["mu_c"]-ab[(a,"V0")]["mu_g"] for a in Jx["V0"] if ab[(a,"V0")]["mu_c"] is not None and ab[(a,"V0")]["mu_g"] is not None]
    m0=float(np.mean(E0)) if E0 else None
    o["N.desc.removed.V0"]=F(1-m0/m0) if (m0 is not None and m0!=0) else None
    for x in ("V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"):
        J=[a for a in Jx["V0"] if a in Jx[x]]
        Ex=[ab[(a,x)]["mu_c"]-ab[(a,x)]["mu_g"] for a in J if ab[(a,x)]["mu_c"] is not None and ab[(a,x)]["mu_g"] is not None]
        o[f"N.desc.removed.{x}"]=(F(1-float(np.mean(Ex))/m0) if (Ex and m0) else None)
def emit_pf10(o,Lg,prows,true_c):
    """Per-arm reasoning share over conflicting contra rows (keyspec §9 PF10); share-first form only."""
    rs={}
    for r in prows:
        if r.get("_edit")!="contra": continue
        if r.get("_cls")!="conflict": continue
        C=r["_C"];Rv=r["_R"]
        if C>0: rs.setdefault(r["_arm"],[]).append(Rv/C)
    for arm in ("V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"):
        vs=rs.get(arm,[])
        o[f"N.pf10.share.{arm}"]=F(float(np.mean(vs))) if vs else None
