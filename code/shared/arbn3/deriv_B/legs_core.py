"""B S5 eval + CORE-R (keyspec §6 S5; §6 CORE-R)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.const import M25
def s5_eval(rows,tasks,gens,b,thN,R):
    """Premium share: pi, L, applicable, hold (keyspec §6 S5)."""
    from analysis.arbn3.deriv_B.legs_s5 import pi_worlds
    N,E=pi_worlds(rows,gens,b,R)
    use=[g for g in gens if N[g] and E[g]]
    if not use:
        return dict(pi=None,pi_lb=None,pi_ub=None,L=None,L_lb=None,L_ub=None,p=None,hold=False,hold_b=False,discord=False,applicable=False)
    pim={g:float(np.mean(N[g]))-float(np.mean(E[g])) for g in use}
    pi=float(np.mean(list(pim.values())))
    rng=np.random.default_rng(3500)
    B=10000;ps=np.empty(B);ls=np.empty(B)
    thNm={g:float(np.mean(thN[g])) for g in use if thN.get(g)}
    thNhat=float(np.mean(list(thNm.values()))) if thNm else 0.0
    for bi in range(B):
        ms=[]
        for g in gens:
            if g in use:
                a=np.array(N[g]);c=np.array(E[g])
                ms.append(float(a[rng.integers(0,len(a),len(a))].mean())-float(c[rng.integers(0,len(c),len(c))].mean()))
            else:
                rng.integers(0,50,50);rng.integers(0,100,100)
        ps[bi]=float(np.mean(ms)) if ms else np.nan
        ls[bi]=-thNhat-0.25*ps[bi]
    L=-thNhat-0.25*pi
    ql=float(np.quantile(ps,0.025,method="linear"));qh=float(np.quantile(ps,0.975,method="linear"))
    pi_lb=2*pi-qh;pi_ub=2*pi-ql
    qll=float(np.quantile(ls,0.025,method="linear"));qlh=float(np.quantile(ls,0.975,method="linear"))
    L_lb=2*L-qlh;L_ub=2*L-qll
    S=(L-0);cnt=int(np.sum((ls-L)>=S));p=float((1+cnt)/10001)
    app=pi_lb>M25
    hold=bool(app and p<0.025);hb=bool(L_lb>0)
    return dict(pi=pi,pi_lb=pi_lb,pi_ub=pi_ub,L=L,L_lb=L_lb,L_ub=L_ub,p=p,hold=hold,hold_b=hb,discord=bool(hold!=hb),applicable=bool(app))
def core_eval(s1,s2,s3,s4):
    """CORE-R IUT; labelled constituents neither hold nor fail (keyspec §6 B3)."""
    ss=[s1,s2,s3,s4]
    use=[s for s in ss if not s.get("label")]
    ps=[s.get("p") for s in use]
    fails=bool(any(s.get("fail") for s in use))
    ok=[p is not None and p<0.025 for p in ps]
    p=max([x for x in ps if x is not None] or [1.0])
    comp={}
    for k,s in (("S1",s1),("S2",s2),("S3",s3),("S4",s4)):
        lab=str(s.get("label") or "")
        comp[k]={"hold":bool(s.get("hold") and not lab),"fail":bool(s.get("fail") and not lab),"label":lab}
    if fails: return {"rule":"REFUTED","p":p,"comp":comp}
    if use and all(ok): return {"rule":"HOLDS","p":p,"comp":comp}
    return {"rule":"INCONCLUSIVE","p":p,"comp":comp}
