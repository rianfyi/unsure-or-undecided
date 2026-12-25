"""B emission: legQ block (keyspec §5)."""
import os
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.legq_full import build_copy
from analysis.arbn3.deriv_B.legq_run import run_frozen,frozen_leaves,etcore_of
from analysis.arbn3.deriv_B.legq_h6 import h6_lists,h6_boot
from analysis.arbn3.deriv_B.legq_commit import commit_eval
GENS=("G1","G2","G3")
def emit_legq(o,base,M,st,tsk,outdir,mods):
    rows=st["legq"];tasks=tsk["legq"]
    tlist=[tasks[k] for k in sorted(tasks)]
    cdir=os.path.join(outdir,f"copy_{M}")
    os.makedirs(cdir,exist_ok=True)
    o["LQ.copy"]=build_copy(base,tlist,rows,cdir,mods["h1"],mods["h2"],mods["x3"])
    gfiles=[os.path.join(cdir,f"think_G{g}.jsonl") for g in (1,2,3)]
    A,B,aout,berr=run_frozen(base,gfiles,"b5c939de",os.path.join(outdir,f"frozen_{M}"))
    o["LQ.frozen.A"]=None
    for h,v in frozen_leaves(A).items(): o[f"LQ.frozen.A.{h}"]=v
    for h,v in frozen_leaves(B).items(): o[f"LQ.frozen.B.{h}"]=v
    ps,p,rule=etcore_of(B)
    for k,v in ps.items(): o[f"LQ.ETcore.c.{k}"]=F(v)
    o["LQ.ETcore.p"]=F(p)
    H6={}
    for b in ("C","R"):
        R2,R3,miss2,miss3=h6_lists(rows,tasks,GENS,b)
        for k,(D,miss) in (("R2",(R2,miss2)),("R3",(R3,miss3))):
            r=h6_boot(D)
            if miss>0 or r["theta"] is None or r.get("deg"):
                t={"theta":F(r.get("theta")),"G1":F(r.get("G1")),"G2":F(r.get("G2")),"G3":F(r.get("G3")),"n":r.get("n",0),"miss":miss,"lb":None,"ub":None,"p":1.0,"hold":False,"hold_b":False,"discord":False,"deg":r.get("deg")}
            else:
                hold=r["p"] is not None and r["p"]<0.025
                hb=r["lb"] is not None and r["lb"]>0.28768207245178085
                t={"theta":F(r["theta"]),"G1":F(r["G1"]),"G2":F(r["G2"]),"G3":F(r["G3"]),"n":r["n"],"miss":miss,"lb":F(r["lb"]),"ub":F(r["ub"]),"p":F(r["p"]),"hold":bool(hold),"hold_b":bool(hb),"discord":bool(hold!=hb),"deg":False}
                t["rev"]=bool(r["ub"] is not None and r["ub"]<0.28768207245178085)
            o[f"LQ.H6.{k}.{b}"]=t
            H6[(k,b)]=t
    for s in ("N","M"):
        c=commit_eval(rows,GENS,s)
        o[f"LQ.commit.{s}"]={"conf":F(c["conf"]),"conf_lo":F(c["conf_lo"]),"reported":bool(c["reported"]),"theta":F(c["theta"]),"lb":F(c["lb"]),"ub":F(c["ub"])}
    return {"A":A,"B":B,"etcore":(ps,p,rule),"H6":H6}
