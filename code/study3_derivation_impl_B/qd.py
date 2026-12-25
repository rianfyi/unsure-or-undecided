"""B qd: frames, N5Q/N6Q, gates, drift stubs."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.const import M25,TAU
def world_vals(worlds):
    per={"G1":[],"G2":[],"G3":[]}
    for (g,w),v in sorted(worlds.items()):
        if g in per: per[g].append(v)
    return per
def gate_qd(per,frame):
    used={g:v for g,v in per.items() if v}
    if not used: return dict(mean=None,G1=None,G2=None,G3=None,n=0,miss=0,lo=None,hi=None,deg=None,k=None,cp_lo=None,gate="NOT_COMPUTABLE")
    r=boot_share(per,frame)
    allv=[x for v in used.values() for x in v]
    deg=len(set(float(x) for x in allv))==1
    if deg:
        n=sum(len(v) for v in used.values());k=sum(1 for x in allv if x==1)
        from analysis.arbn3.deriv_B.const import cp
        c=cp(n)
        if k==n and c>TAU: g="PASS"
        elif k==0 and (1-c)<TAU: g="FAIL"
        else: g="UNRESOLVED"
        return dict(mean=r["mean"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=n,miss=0,lo=None,hi=None,deg=True,k=k,cp_lo=c,gate=g)
    lo,hi=r["lo"],r["hi"]
    g="PASS" if lo>TAU else ("FAIL" if hi<TAU else "UNRESOLVED")
    return dict(mean=r["mean"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=r["n"],miss=0,lo=lo,hi=hi,deg=False,k=None,cp_lo=None,gate=g)
def hyp_boot(th):
    if th.get("theta") is None or th.get("p") is None: return "NOT_COMPUTABLE",1.0
    return None,th["p"]
