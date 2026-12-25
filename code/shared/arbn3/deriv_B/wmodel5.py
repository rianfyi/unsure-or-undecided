"""B emission: legs block (keyspec §6, §10 legs)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.legs_full import s1_worlds,s1_eval,corr_of
from analysis.arbn3.deriv_B.legs_cost import s2_worlds,s4_worlds,ev_tb,s3_eval
from analysis.arbn3.deriv_B.legs_core import s5_eval,core_eval
from analysis.arbn3.deriv_B.const import M25
from analysis.arbn3.deriv_B.emit_nb_c23 import nb_of
GENS=("G1","G2","G3")
def xarm_of(reg):
    return "ET-3"
def emit_legs(o,M,st,tsk,reg,R):
    rows=st["legs"];tasks=tsk["legs"];xa=xarm_of(reg)
    arms=sorted(set(r["_arm"] for r in rows))
    for arm in arms:
        rs=[r for r in rows if r["_s"]=="E" and r["_arm"]==arm]
        cc={"a":0,"b":0,"BOTH":0,"CONFLICT":0,"OTHER":0,"NONE":0}
        for r in rs:
            k=r["_cls"] if r["_cls"] in cc else "NONE"
            cc[k]+=1
        for cl,n in cc.items(): o[f"S.cell.E.{arm}.{cl}"]=n
        o[f"S.cell.E.{arm}.n"]=len(rs);o[f"S.cell.E.{arm}.capped"]=sum(1 for r in rs if r["_cap"])
    per,ms1=s1_worlds(rows,tasks,GENS,xa,R)
    s1=s1_eval(per,ms1)
    s1["fail"]=bool(s1.get("lb") is not None and s1["lb"]>0.05)
    o["S.S1"]={k:(F(v) if k in ("theta","G1","G2","G3","lb","ub","p","ub_cp") else v) for k,v in s1.items() if k in ("theta","G1","G2","G3","n","miss","lb","ub","p","hold","hold_b","discord","deg","b","ub_cp")}
    thN={};S2={};S4={}
    for b in ("C","R","A"):
        for rd in ("prim","cap2","capx"):
            p2,m2=s2_worlds(rows,GENS,xa,b,rd,R)
            r2=ev_tb(p2,m2,-1,-M25,lambda r:r["ub"] is not None and r["ub"]<-M25,lambda r:r["lb"] is not None and r["lb"]>-M25,fr=50)
            S2[(b,rd)]=(r2,p2)
            if rd=="prim":
                o[f"S.S2.{b}"]={k:(F(v) if isinstance(v,float) else v) for k,v in r2.items() if k in ("theta","G1","G2","G3","n","miss","lb","ub","p","hold","hold_b","discord","deg")}
            p4,m4=s4_worlds(rows,GENS,xa,b,rd,R)
            r4=ev_tb(p4,m4,-1,M25,lambda r:r["ub"] is not None and r["ub"]<M25,lambda r:r["lb"] is not None and r["lb"]>M25,fr=100)
            S4[(b,rd)]=(r4,p4)
            if rd=="prim":
                o[f"S.S4.{b}"]={k:(F(v) if isinstance(v,float) else v) for k,v in r4.items() if k in ("theta","G1","G2","G3","n","miss","lb","ub","p","hold","hold_b","discord","deg")}
    for b in ("C","R","A"):
        for rd in ("prim","cap2","capx"):
            for DD in (S2,S4):
                r,_=DD[(b,rd)]
                lab=[]
                if S2[(b,"prim")][0].get("hold")!=S2[("R" if b=="C" else "C","prim")][0].get("hold") and DD is S2: lab.append("R-DIVERGENT")
                if S4[(b,"prim")][0].get("hold")!=S4[("R" if b=="C" else "C","prim")][0].get("hold") and DD is S4: lab.append("R-DIVERGENT")
                if r.get("hold")!=DD[(b,"prim")][0].get("hold"): lab.append("CAP-SENSITIVE")
                r["label"]="+".join(sorted(set(lab)))
    s3=s3_eval(rows,GENS,xa,R)
    o["S.S3"]={k:(F(v) if isinstance(v,float) else v) for k,v in s3.items() if k in ("mean","G1","G2","G3","n","miss","lo","hi","p","hold","hold_b","discord","deg","k","cp_lo")}
    o["S.S3"]["per_g"]={g:F(v) for g,v in (s3.get("per_g") or {}).items()}
    S5={}
    for b in ("C","R","A"):
        p2,_=s2_worlds(rows,GENS,xa,b,"prim",R)
        r5=s5_eval(rows,tasks,GENS,b,p2,R)
        S5[b]=r5
    if S5["C"].get("hold")!=S5["R"].get("hold"):
        for b in ("C","R","A"): S5[b]["label"]="R-DIVERGENT"
    else:
        for b in ("C","R","A"): S5[b]["label"]=""
    for b in ("C","R","A"):
        o[f"S.S5.{b}"]={k:(F(v) if isinstance(v,float) else v) for k,v in S5[b].items() if k in ("pi","pi_lb","pi_ub","L","L_lb","L_ub","p","hold","hold_b","discord","applicable")}
    core=core_eval(s1,S2[("C","prim")][0],{**s3,"label":""},S4[("C","prim")][0])
    o["S.CORE"]=core
    o["S.nb"]=nb_of(rows,lambda r:r["_cls"],lambda r:r["_ct"])
    from analysis.arbn3.deriv_B.emit_curve import emit_curve
    emit_curve(o,rows)
    return {"S1":s1,"S2":S2,"S3":s3,"S4":S4,"S5":S5,"CORE":core,"xa":xa}
