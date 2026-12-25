"""B emission: QD block (keyspec §4, §10)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.qd_full import QMAP,contrast,gate
from analysis.arbn3.deriv_B.qd_rule import qd_h,const_hold
from analysis.arbn3.deriv_B.emit_nb_c23 import nb_of
G_CR=["G2","G3"];G_P=["G1","G2","G3"]
def qd_rows_of(st,M):
    if "qd" in st: return st["qd"]
    if M=="gptoss120b" and "legq" in st:
        return [r for r in st["legq"] if r["_arm"] in ("CR-Q-1","CR-Q-2","PD-Q-1","DA-1","DA-2","P-1")]
    return []
def emit_qd(o,M,st,tsk,tasks,eligM,emit=True,write=True):
    rows=qd_rows_of(st,M)
    out={"rows":rows,"tasks":tasks}
    elM=bool((eligM or {}).get("final"))
    for s in ("N","M"):
        scope_arms=("CR-Q-1","CR-Q-2","DA-1","DA-2") if s=="M" else ("CR-Q-1","CR-Q-2","PD-Q-1","DA-1","DA-2","P-1")
        gens=G_CR if s=="M" else G_P
        for arm in ("CR-Q-1","CR-Q-2","PD-Q-1","DA-1","DA-2","P-1"):
            if arm not in scope_arms: continue
            cc={};cap=0
            for r in rows:
                if r["_gen"] not in gens or r["_s"]!=s or r["_arm"]!=arm: continue
                cc[r["_cls"]]=cc.get(r["_cls"],0)+1
                if r["_cap"]: cap+=1
            if not write: continue
            for cl,n in cc.items():
                if n>0 and cl in ("a","b","BOTH","CONFLICT","OTHER","NONE"): o[f"Q.{s}.cls.{arm}.{cl}"]=n
            o[f"Q.{s}.capped.{arm}"]=cap
        for rd in ("prim","cap2","capx"):
            for b in ("C","R","A"):
                for (x,y) in (("CR-Q-1","DA-1"),("CR-Q-2","DA-2"),("P-1","PD-Q-1")):
                    qx=f"{QMAP[x]}-{QMAP[y]}"
                    gs=G_CR if y.startswith("DA") else G_P
                    c=contrast(tasks,rows,x,y,s,b,rd,gs)
                    out[(s,rd,b,qx)]=c
                    if s=="M" and not elM:
                        c=dict(c,lb=None,ub=None,p=None,hold=False,hold_b=False,discord=False)
                    tag=f"Q.{s}.{rd}.{b}.d.{qx}"
                    if not write: continue
                    o[tag]={"theta":F(c["theta"]),"G1":F(c["G1"]),"G2":F(c["G2"]),"G3":F(c["G3"]),"n":c["n"],"miss":c["miss"],"lb":F(c["lb"]),"ub":F(c["ub"]),"p":F(c["p"]),"hold":c["hold"],"hold_b":c["hold_b"],"discord":c["discord"],"deg":c["deg"]}
        for rd in ("prim","cap2","capx"):
            for arm,isv in (("CR-Q-1",False),("CR-Q-2",False),("DA-1",False),("DA-2",False),("PD-Q-1",False),("P-1",True)):
                qa=QMAP[arm]
                gs=G_CR if qa in ("CRQ1","CRQ2","DA1","DA2") else G_P
                g=gate(tasks,rows,s,arm,"C",rd,gs,is_val=isv)
                qs=("F_"+qa) if not isv else "VAL_P1"
                for b in ("C","R","A"):
                    out[(s,rd,b,qs)]=g
                    gg=dict(g)
                    if s=="M" and not elM:
                        gg=dict(gg,lo=None,hi=None,gate="NOT_COMPUTABLE")
                    if not write: continue
                    o[f"Q.{s}.{rd}.{b}.s.{qs}"]={"mean":F(gg["mean"]),"G1":F(gg["G1"]),"G2":F(gg["G2"]),"G3":F(gg["G3"]),"n":gg["n"],"miss":gg["miss"],"lo":F(gg["lo"]),"hi":F(gg["hi"]),"deg":gg["deg"],"k":gg["k"],"cp_lo":F(gg["cp_lo"]),"gate":gg["gate"]}
    return out
