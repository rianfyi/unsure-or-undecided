"""B QD contrasts/gates/rules (keyspec §4)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.const import M25,TAU
QMAP={"CR-Q-1":"CRQ1","CR-Q-2":"CRQ2","PD-Q-1":"PDQ1","DA-1":"DA1","DA-2":"DA2","P-1":"P1"}
QR={v:k for k,v in QMAP.items()}
def key_of(cands,val):
    for k,v in (cands or {}).items():
        if str(v)==str(val): return k
    return None
def target_key(task,arm):
    """Target key k for §4.1 rows (keyspec §1)."""
    m=task.get("meta",{});c=m.get("candidates",{})
    if arm in ("CR-Q-1","CR-Q-2"): return key_of(c,m.get("qd_target"))
    if arm in ("DA-1","DA-2","PD-Q-1"): return key_of(c,m.get("first_listed_value"))
    return None
def cost(r,b,rd):
    v={"C":r["_C"],"R":r["_R"],"A":r["_A"]}[b]
    if rd=="cap2" and r["_cap"]: v=2*v
    return v
def arm_worlds(rows,gen,s,arm,b,rd,capx_drop=False):
    """(gen,w)->(cost,F,cap). capx drops capped here."""
    d={}
    for r in rows:
        if r["_gen"]!=gen or r["_s"]!=s or r["_arm"]!=arm: continue
        if r["_cls"] is None and r["_ct"]=="": continue
        if rd=="capx" and r["_cap"]: continue
        d[(gen,str(r["_w"]))]=(cost(r,b,rd),bool(r["_F"]),bool(r["_cap"]))
    return d
def frame_worlds(tasks,gen,s,arms):
    ws=set()
    for t in tasks.values():
        m=t.get("meta",{})
        if m.get("generator")==gen and m.get("stratum")==s and m.get("arm") in arms:
            ws.add(str(t.get("doc")))
    return sorted(ws)
def pair_lists(tasks,rows,x,y,gen,s,b,rd):
    """Frame-ordered per-world ln diffs; miss = frame worlds lacking x+y."""
    fr=frame_worlds(tasks,gen,s,(x,y))
    dx=arm_worlds(rows,gen,s,x,b,rd);dy=arm_worlds(rows,gen,s,y,b,rd)
    vs=[];miss=0
    for w in fr:
        a=dx.get((gen,w));c=dy.get((gen,w))
        if a is None or c is None: miss+=1;continue
        if rd=="capx" and (a[2] or c[2]): miss+=1;continue
        if a[0]>0 and c[0]>0: vs.append(math.log(a[0])-math.log(c[0]))
        else: miss+=1
    return vs,miss,fr
def contrast(tasks,rows,x,y,s,b,rd,gens,frn=50):
    """Bootstrap contrast over gens (keyspec §4.2)."""
    per={};miss=0
    for g in gens:
        vs,m,_=pair_lists(tasks,rows,x,y,g,s,b,rd)
        miss+=m
        if vs: per[g]=vs
    if rd in ("prim","cap2") and miss>0:
        return dict(theta=None,G1=None,G2=None,G3=None,n=0,miss=miss,lb=None,ub=None,p=None,hold=False,hold_b=False,discord=False,deg=None)
    if not per:
        return dict(theta=None,G1=None,G2=None,G3=None,n=0,miss=miss,lb=None,ub=None,p=None,hold=False,hold_b=False,discord=False,deg=None)
    # Spec §4.2 "N5-Q s=−1, N6-Q s=+1, m=+m25": N5-Q=Δ(CR-Q,DA), N6-Q=Δ(P-1,PD-Q-1).
    sgn=1 if (x,y)==("P-1","PD-Q-1") else -1
    r=boot_contrast(per,{"G1":frn,"G2":frn,"G3":frn},sgn,M25)
    return dict(theta=r["theta"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=r["n"],miss=miss,lb=r["lb"],ub=r["ub"],p=r["p"],hold=False,hold_b=False,discord=False,deg=r["deg"])
def gate(tasks,rows,s,arm,b,rd,gens,frn=50,is_val=False):
    """Share gate over constituent worlds (keyspec §4.2-4.3)."""
    from analysis.arbn3.deriv_B.qd import gate_qd
    fr={g:frame_worlds(tasks,g,s,(arm,)) for g in gens}
    per={};miss=0
    for g in gens:
        vals=[]
        seen=set()
        for r in rows:
            if r["_gen"]!=g or r["_s"]!=s or r["_arm"]!=arm: continue
            if rd=="capx" and r["_cap"]: continue
            seen.add(str(r["_w"]))
            vals.append(1.0 if bool(r["_VAL" if is_val else "_F"]) else 0.0)
        miss+=len([w for w in fr[g] if w not in seen])
        if vals: per[g]=vals
    if rd in ("prim","cap2") and miss>0:
        return dict(mean=None,G1=None,G2=None,G3=None,n=0,miss=miss,lo=None,hi=None,deg=None,k=None,cp_lo=None,gate="NOT_COMPUTABLE")
    if not per:
        return dict(mean=None,G1=None,G2=None,G3=None,n=0,miss=miss,lo=None,hi=None,deg=None,k=None,cp_lo=None,gate="NOT_COMPUTABLE")
    r=gate_qd(per,{"G1":frn,"G2":frn,"G3":frn})
    r["miss"]=miss;return r
