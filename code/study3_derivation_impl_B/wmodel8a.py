"""B emit_all blocks A: legN/c23/QD/legs/legQ (keyspec §3-6, §10)."""
from analysis.arbn3.deriv_B.out import F
def ctx_R(minfo):
    return {t:(minfo["tags"][t].get("R",1)) for t in minfo["tags"]}
def do_legn(o,M,st,tsk,ctx):
    from analysis.arbn3.deriv_B.wmodel2 import emit_legn,emit_c23p70
    from analysis.arbn3.deriv_B.wmodel6 import legn_bundle,words_of,cell_info,cohort_unstable
    Lg,tc=emit_legn(o,M,st,tsk,ctx)
    C=None
    if "c23" in st:
        C=emit_c23p70(o,M,st,tsk,ctx,Lg)
    bun=legn_bundle(Lg,tc);W=words_of(Lg)
    unsolv=bool(Lg["unsolv"])
    cohort=cohort_unstable(Lg,tc,C) if C is not None else False
    R0=Lg["R"][("all","prim","C")]
    comps={"N3":bool(R0["I"].get("N3cs")),"N9W":bool(R0["I"].get("N9Wcs"))}
    ag={k:v.get("sens",False) for k,v in ((kk,o[f"N.agree.{kk}"]) for kk in ("PA-P","PAb-Pb","PA-PD","PAb-PDb"))}
    denoms={"N8W":bool(ag["PA-P"] or ag["PAb-Pb"]),"N9W":bool(ag["PA-PD"] or ag["PAb-PDb"])}
    ci=cell_info(Lg["byc"],("V1","V1b","D","Db","PD","PDb","PA","PAb"),("V1","V1b","D","Db","PD","PDb","PA","PAb"))
    return {"Lg":Lg,"tc":tc,"bun":bun,"W":W,"unsolv":unsolv,"cohort":cohort,"comps":comps,"denoms":denoms,"capinfo":ci,"C23":C}
def do_qd(o,base,reg,M,st,tsk,eligM):
    from analysis.arbn3.deriv_B.wmodel3 import emit_qd
    from analysis.arbn3.deriv_B.wmodel6 import qd_assemble
    from analysis.arbn3.deriv_B.qd_desc import drift,rep_stgate,stref_tokgap,qnb_pf10
    if "qd" in st: tasks=tsk["qd"]
    elif M=="gptoss120b" and "legq" in st: tasks=tsk["legq"]
    else: return None,None
    write=("qd" in st)
    if write: o["Q.elig.M"]=eligM;o["Q.elig.N"]={"rule":True}
    qd=emit_qd(o,M,st,tsk,tasks,eligM,emit=True,write=write)
    run_rows=qd["rows"]
    info,F2Q,F3=qd_assemble(o,qd,eligM,True,write=write)
    if "stored" in st:
        for b in ("C","R","A"): drift(o,run_rows,st["stored"],("G1","G2","G3"),b,tasks)
        for s in ("N","M"): rep_stgate(o,run_rows,st["stored"],tasks,s,("G1","G2","G3"))
    if "stored" in st:
        for s in ("N","M"): stref_tokgap(o,run_rows,st.get("stored",[]),s,("G1","G2","G3"))
    if write: qnb_pf10(o,run_rows,qd,tasks,uncutM=not bool(reg.get("qd_M_cut",False)))
    return qd,(info,F2Q,F3)
