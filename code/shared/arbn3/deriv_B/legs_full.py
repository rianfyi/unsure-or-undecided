"""B legS worlds + S1-S4 (keyspec §6 S1-S4)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.legs import binom_p,cp_ub
from analysis.arbn3.deriv_B.const import M25,TAU
def rep_mean(vs):
    vs=[v for v in vs if v is not None]
    return float(np.mean(vs)) if vs else None
def eco(rows):
    """Index legs rows: E twins / N items with rep means."""
    E={};N={};miss=0
    return E,N,miss
def world_rep(rows,gen,w,arm,rep,st=None):
    # Spec §6 θ_E twin-mean: S4 passes st="E" (E and N share docs, so twin rows must be E-stratum).
    rs=[r for r in rows if r["_gen"]==gen and str(r["_w"])==str(w) and r["_arm"]==arm and r.get("rep",0)==rep]
    if st is not None: rs=[r for r in rs if r["_s"]==st]
    return rs
def twins_of(rows,gen,w,arm,rep,st=None):
    d={}
    for r in world_rep(rows,gen,w,arm,rep,st): d[r["_twin"]]=r
    return d
def fail_of(r,corr):
    if r is None: return None
    if r["_cap"]: return True
    c=r["_cls"]
    if c in ("CONFLICT","BOTH","OTHER","NONE",""): return True
    if c not in ("a","b"): return True
    return not corr
def s1_worlds(rows,tasks,gens,xarm="ET-3",R=2):
    """E rep-mean failure diffs f(x)-f(U) (keyspec §6 S1)."""
    per={g:[] for g in gens};miss=0
    Ew=sorted(set(str(r["_w"]) for r in rows if r["_s"]=="E"))
    for g in gens:
        for w in [w for w in Ew if any(r["_gen"]==g and str(r["_w"])==w for r in rows if r["_s"]=="E")]:
            dw=[]
            for rep in range(R):
                tx=twins_of(rows,g,w,xarm,rep);tu=twins_of(rows,g,w,"U",rep)
                fx=None;fu=None
                for t in (1,2):
                    rx=tx.get(t);ru=tu.get(t)
                    cx=None if rx is None else fail_of(rx,corr_of(tasks,rx))
                    cu=False if ru is None else fail_of(ru,corr_of(tasks,ru))
                    if rx is None: cx=True
                    fx=cx if fx is None else (fx or cx)
                    fu=cu if fu is None else (fu or cu)
                if fx is None or fu is None: miss+=1;continue
                dw.append(float(fx)-float(fu))
            if dw: per[g].append(float(np.mean(dw)))
    return per,miss
def corr_of(tasks,r):
    """E correctness from task gold (legs has no target_k; keyspec §6 S1)."""
    t=tasks.get(r["key"],{});gold=t.get("gold")
    m=t.get("meta",{});c=m.get("candidates",{})
    if gold is None or r["_cls"] not in ("a","b"): return False
    return str(c.get(r["_cls"]))==str(gold)
def s1_eval(per,miss):
    from analysis.arbn3.deriv_B.stats import boot_contrast as bc
    r=bc({g:v for g,v in per.items() if v},{"G1":100,"G2":100,"G3":100},-1,0.05)
    vals=[x for v in per.values() for x in v]
    if miss>0 and not vals:
        return dict(theta=None,G1=None,G2=None,G3=None,n=0,miss=miss,lb=None,ub=None,p=None,hold=False,hold_b=False,discord=False,deg=None,b=None,ub_cp=None)
    if r["theta"] is None:
        return dict(theta=None,G1=None,G2=None,G3=None,n=0,miss=miss,lb=None,ub=None,p=None,hold=False,hold_b=False,discord=False,deg=None,b=None,ub_cp=None)
    hold=r["p"] is not None and r["p"]<0.025
    hb=r["ub"] is not None and r["ub"]<0.05
    harm=r["lb"] is not None and r["lb"]>0.05
    deg=r.get("deg")
    b=None;ubc=None;hh=hold
    if deg:
        b=sum(1 for x in vals if x>0)
        ubc=cp_ub(b,300);hh=ubc<0.05
        p=binom_p(b,300,0.05)
        return dict(theta=r["theta"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=r["n"],miss=miss,lb=None,ub=None,p=p,hold=bool(p<0.025),hold_b=bool(hh),discord=bool((p<0.025)!=hh),deg=True,b=b,ub_cp=ubc)
    return dict(theta=r["theta"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=r["n"],miss=miss,lb=r["lb"],ub=r["ub"],p=r["p"],hold=bool(hold),hold_b=bool(hb),discord=bool(hold!=hb),deg=bool(deg),b=None,ub_cp=None)
