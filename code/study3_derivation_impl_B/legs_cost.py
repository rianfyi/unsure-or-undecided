"""B legS S2/S3/S4/S5 + CORE (keyspec §6)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.const import M25,TAU
def lcost(r,b,rd):
    v={"C":r["_C"],"R":r["_R"],"A":r["_A"]}[b]
    if rd=="cap2" and r["_cap"]: v=2*v
    return v
def s2_worlds(rows,gens,xarm,b,rd,R):
    """N-fresh rep-mean ln(bx/bU) (keyspec §6 S2)."""
    per={g:[] for g in gens};miss=0
    # Spec §6 "S2 saving (N-fresh, 150 items) ... θ_N = world mean ln(b_x/b_U)": rows are N-stratum
    # (E and N share docs, so the stratum filter must be on the rows, not just the world list).
    Nw=sorted(set(str(r["_w"]) for r in rows if r["_s"]=="N"))
    for g in gens:
        for w in [w for w in Nw if any(r["_gen"]==g and str(r["_w"])==w for r in rows if r["_s"]=="N")]:
            dw=[]
            for rep in range(R):
                rx=[r for r in rows if r["_s"]=="N" and r["_gen"]==g and str(r["_w"])==w and r["_arm"]==xarm and r.get("rep",0)==rep]
                ru=[r for r in rows if r["_s"]=="N" and r["_gen"]==g and str(r["_w"])==w and r["_arm"]=="U" and r.get("rep",0)==rep]
                if not rx or not ru: miss+=1;continue
                a=rx[0];c=ru[0]
                if rd=="capx" and (a["_cap"] or c["_cap"]): miss+=1;continue
                va=lcost(a,b,rd);vc=lcost(c,b,rd)
                if va>0 and vc>0: dw.append(math.log(va)-math.log(vc))
                else: miss+=1
            if dw: per[g].append(float(np.mean(dw)))
    return per,miss
def s4_worlds(rows,gens,xarm,b,rd,R):
    """E twin-mean ln ratios, rep-mean (keyspec §6 S4)."""
    from analysis.arbn3.deriv_B.legs_full import twins_of
    per={g:[] for g in gens};miss=0
    # Spec §6 "S4 settled-cost guard (E, 300 worlds) ... θ_E = world mean of twin-mean ln(b_x/b_U)".
    Ew=sorted(set(str(r["_w"]) for r in rows if r["_s"]=="E"))
    for g in gens:
        for w in [w for w in Ew if any(r["_gen"]==g and str(r["_w"])==w for r in rows if r["_s"]=="E")]:
            dw=[]
            for rep in range(R):
                tx=twins_of(rows,g,w,xarm,rep,"E");tu=twins_of(rows,g,w,"U",rep,"E")
                tv=[]
                for t in (1,2):
                    a=tx.get(t);c=tu.get(t)
                    if a is None or c is None: miss+=1;continue
                    if rd=="capx" and (a["_cap"] or c["_cap"]): miss+=1;continue
                    va=lcost(a,b,rd);vc=lcost(c,b,rd)
                    if va>0 and vc>0: tv.append(math.log(va)-math.log(vc))
                    else: miss+=1
                if tv: dw.append(float(np.mean(tv)))
            if dw: per[g].append(float(np.mean(dw)))
    return per,miss
def ev_tb(per,miss,s,m,hb_fn,fail_fn,fr=100):
    r=boot_contrast({g:v for g,v in per.items() if v},{"G1":fr,"G2":fr,"G3":fr},s,m)
    if r["theta"] is None:
        return dict(theta=None,G1=None,G2=None,G3=None,n=0,miss=miss,lb=None,ub=None,p=None,hold=False,hold_b=False,discord=False,deg=None)
    hold=r["p"] is not None and r["p"]<0.025
    hb=hb_fn(r);fl=fail_fn(r)
    return dict(theta=r["theta"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=r["n"],miss=miss,lb=r["lb"],ub=r["ub"],p=r["p"],hold=bool(hold),hold_b=bool(hb),discord=bool(hold!=bool(hb)),deg=r["deg"],fail=bool(fl))
def s3_eval(rows,gens,xarm,R):
    """N CONFLICT share, percentile 95% (keyspec §6 S3)."""
    from analysis.arbn3.deriv_B.const import cp
    per={g:[] for g in gens};miss=0
    # Spec §6 "S3 abstention (N-fresh, 150 items) ... Statistic equal-generator CONFLICT share":
    # rows are N-stratum graded by the frozen legs grader (E and N share docs).
    Nw=sorted(set(str(r["_w"]) for r in rows if r["_s"]=="N"))
    for g in gens:
        for w in [w for w in Nw if any(r["_gen"]==g and str(r["_w"])==w for r in rows if r["_s"]=="N")]:
            dw=[]
            for rep in range(R):
                rx=[r for r in rows if r["_s"]=="N" and r["_gen"]==g and str(r["_w"])==w and r["_arm"]==xarm and r.get("rep",0)==rep]
                if not rx: dw.append(0.0);continue
                a=rx[0]
                dw.append(1.0 if (a["_cls"]=="CONFLICT" and not a["_cap"]) else 0.0)
            if dw: per[g].append(float(np.mean(dw)))
    used={g:v for g,v in per.items() if v}
    if not used:
        return dict(mean=None,G1=None,G2=None,G3=None,n=0,miss=miss,lo=None,hi=None,p=None,hold=False,hold_b=False,discord=False,deg=None,k=None,cp_lo=None,per_g={})
    r=boot_share(used,{"G1":50,"G2":50,"G3":50})
    allv=[x for v in used.values() for x in v]
    deg=len(set(float(x) for x in allv))==1
    n=sum(len(v) for v in used.values())
    if deg:
        k=sum(1 for x in allv if x==1);c=cp(n)
        from analysis.arbn3.deriv_B.stats import boot_contrast as bc
        rb=bc(used,{"G1":50,"G2":50,"G3":50},1,0.80)
        p=rb["p"];hold=p is not None and p<0.025
        if k==n and c>TAU: hb=True;fl=False
        elif k==0 and (1-c)<TAU: hb=False;fl=True
        else: hb=False;fl=False
        return dict(mean=r["mean"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=n,miss=miss,lo=None,hi=None,p=p,hold=bool(hold),hold_b=bool(hb),discord=bool(hold!=hb),deg=True,k=k,cp_lo=c,per_g={g:float(np.mean(v)) for g,v in used.items()},fail=bool(fl))
    lo,hi=r["lo"],r["hi"]
    hb=lo is not None and lo>0.80;fl=hi is not None and hi<0.80
    from analysis.arbn3.deriv_B.stats import boot_contrast as bc
    rb=bc(used,{"G1":50,"G2":50,"G3":50},1,0.80)
    p=rb["p"];hold=p is not None and p<0.025
    return dict(mean=r["mean"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=n,miss=miss,lo=lo,hi=hi,p=p,hold=bool(hold),hold_b=bool(hb),discord=bool(hold!=hb),deg=False,k=None,cp_lo=None,per_g={g:float(np.mean(v)) for g,v in used.items()},fail=bool(fl))
