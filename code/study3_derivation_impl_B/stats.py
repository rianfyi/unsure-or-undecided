"""B stats §4.2."""
import math
import numpy as np
from scipy import stats as st
from analysis.arbn3.deriv_B.const import M25,TAU,cp
def t_contrast(vals,m=M25,direc="gt"):
    vals=[float(v) for v in vals if v==v and math.isfinite(v)]
    n=len(vals)
    if n<1: return dict(n=0,mean=None,sd=None,lb=None,ub=None,p=None)
    mean=float(np.mean(vals))
    sd=float(np.std(vals,ddof=1)) if n>=2 else None
    if n<3 or sd==0 or sd is None or not math.isfinite(sd):
        return dict(n=n,mean=mean,sd=sd,lb=None,ub=None,p=None)
    se=sd/math.sqrt(n);df=n-1;q=float(st.t.ppf(0.975,df))
    lb=mean-q*se;ub=mean+q*se;z=(mean-m)/se
    p=float(st.t.sf(z,df)) if direc=="gt" else float(st.t.cdf(z,df))
    return dict(n=n,mean=mean,sd=sd,se=se,df=df,q=q,lb=lb,ub=ub,p=p)
def t_p_at(vals,m=M25,direc="gt"):
    """One-sided t p at the margin, HOLDS direction (prespec §8). None if n<3/sd=0."""
    vals=[float(v) for v in vals if v==v and math.isfinite(v)]
    n=len(vals)
    if n<3: return None
    mean=float(np.mean(vals));sd=float(np.std(vals,ddof=1))
    if sd==0 or not math.isfinite(sd): return None
    se=sd/math.sqrt(n);df=n-1;z=(mean-m)/se
    return float(st.t.sf(z,df)) if direc=="gt" else float(st.t.cdf(z,df))
def tost_p(vals,m=M25):
    """Equivalence p = max of the two one-sided p's at -m and +m (keyspec §3.2 N9-W; prespec §5)."""
    plo=t_p_at(vals,m,"lt");phi=t_p_at(vals,-m,"gt")
    if plo is None or phi is None: return None
    return max(plo,phi)
def share_gate(shares):
    shares=[float(s) for s in shares]
    n=len(shares)
    if n==0: return dict(n=0,mean=None,sd=None,lo=None,hi=None,deg=False,k=None,cp_lo=None,gate="NOT_COMPUTABLE")
    mean=float(np.mean(shares))
    sd=float(np.std(shares,ddof=1)) if n>=2 else None
    deg=(n>=3 and sd==0.0)
    if n<3: return dict(n=n,mean=mean,sd=sd,lo=None,hi=None,deg=False,k=None,cp_lo=None,gate="NOT_COMPUTABLE")
    if deg:
        k=int(sum(1 for s in shares if s>TAU));c=cp(n)
        if k==n and c>TAU: g="PASS"
        elif k==0 and (1-c)<TAU: g="FAIL"
        else: g="UNRESOLVED"
        return dict(n=n,mean=mean,sd=sd,lo=None,hi=None,deg=True,k=k,cp_lo=c,gate=g)
    se=sd/math.sqrt(n);q=float(st.t.ppf(0.975,n-1))
    lo=mean-q*se;hi=mean+q*se
    g="PASS" if lo>TAU else ("FAIL" if hi<TAU else "UNRESOLVED")
    return dict(n=n,mean=mean,sd=sd,lo=lo,hi=hi,deg=False,k=None,cp_lo=None,gate=g)
def boot_contrast(per_g,frame_n,s,m):
    rng=np.random.default_rng(3500)
    used={g:v for g,v in per_g.items() if v is not None and len(v)>0}
    if not used:
        return dict(theta=None,G1=None,G2=None,G3=None,n=0,miss=None,lb=None,ub=None,p=None,hold=False,hold_b=None,discord=False,deg=None,_star=None)
    gm={g:float(np.mean(v)) for g,v in used.items()}
    th=float(np.mean(list(gm.values())))
    n=sum(len(v) for v in used.values())
    allv=[x for v in used.values() for x in v]
    deg=len(set(float(x) for x in allv))==1
    B=10000;stars=np.empty(B)
    for b in range(B):
        ms=[]
        for g in ("G1","G2","G3"):
            fn=frame_n.get(g,50)
            if g in used:
                v=np.array(used[g]);idx=rng.integers(0,len(v),len(v));ms.append(float(v[idx].mean()))
            else:
                idx=rng.integers(0,fn,fn)
        stars[b]=float(np.mean(ms)) if ms else np.nan
    S=s*(th-m);cnt=int(np.sum(s*(stars-th)>=S));p=float((1+cnt)/10001)
    qlo=float(np.quantile(stars,0.025,method="linear"));qhi=float(np.quantile(stars,0.975,method="linear"))
    lb=2*th-qhi;ub=2*th-qlo
    out=dict(theta=th,G1=gm.get("G1"),G2=gm.get("G2"),G3=gm.get("G3"),n=n,miss=0,lb=lb,ub=ub,p=p,hold=bool(p<0.025),hold_b=None,discord=False,deg=bool(deg),_star=stars)
    return out
def boot_share(per_g,frame_n):
    rng=np.random.default_rng(3500)
    used={g:v for g,v in per_g.items() if v is not None and len(v)>0}
    if not used:
        return dict(mean=None,G1=None,G2=None,G3=None,n=0,miss=None,lo=None,hi=None,deg=None,k=None,cp_lo=None,gate="NOT_COMPUTABLE",_star=None)
    gm={g:float(np.mean(v)) for g,v in used.items()}
    th=float(np.mean(list(gm.values())));n=sum(len(v) for v in used.values())
    B=10000;stars=np.empty(B)
    for b in range(B):
        ms=[]
        for g in ("G1","G2","G3"):
            fn=frame_n.get(g,50)
            if g in used:
                v=np.array(used[g]);idx=rng.integers(0,len(v),len(v));ms.append(float(v[idx].mean()))
            else: idx=rng.integers(0,fn,fn)
        stars[b]=float(np.mean(ms)) if ms else np.nan
    lo=float(np.quantile(stars,0.025,method="linear"));hi=float(np.quantile(stars,0.975,method="linear"))
    return dict(mean=th,G1=gm.get("G1"),G2=gm.get("G2"),G3=gm.get("G3"),n=n,miss=0,lo=lo,hi=hi,_star=stars)
