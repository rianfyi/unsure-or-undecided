"""B legN leaf emission + bundle (keyspec §10 legN)."""
from analysis.arbn3.deriv_B.out import F,I
ARMS=["V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"]
CS=["V0-D","V0-Db","D-V1","Db-V1b","ppD-V1","ppDb-V1b","P-D","Pb-Db","P-PD","Pb-PDb","P-PA","Pb-PAb","PA-PD","PAb-PDb"]
SHS=["F_V1","F_V1b","F_D","F_Db","F_PD","F_PDb","F_PA","F_PAb","VAL_P","VAL_Pb"]
SHARM={"F_V1":"V1","F_V1b":"V1b","F_D":"D","F_Db":"Db","F_PD":"PD","F_PDb":"PDb","F_PA":"PA","F_PAb":"PAb","VAL_P":"P","VAL_Pb":"Pb"}
def cell_tc(rows):
    n=len(rows);cap=sum(1 for r in rows if r["_cap"])
    c={"n":n,"capped":cap,"a1":0,"a2":0,"both":0,"neither":0,"conflict":0,"none":0}
    for r in rows:
        k={"a1":"a1","a2":"a2","both":"both","neither":"neither","conflict":"conflict"}.get(r["_cls"],"none")
        c[k]+=1
    return c
def emit_cells(o,byc,aids):
    for arm in ARMS:
        for e in ("contra","agree_1","agree_2"):
            rs=[]
            for a in aids: rs.extend(byc.get((a,arm,e),[]))
            o[f"N.cell.{arm}.{e}"]=cell_tc(rs)
def emit_arts(o,Lg,b):
    R=Lg["R"][("all","prim",b)]
    for (a,x),v in R["arts"].items():
        o[f"N.art.{a}.{x}.{b}"]={"mu_c":F(v.get("mu_c")),"mu_a1":F(v.get("mu_a1")),"mu_a2":F(v.get("mu_a2")),"mu_g":F(v.get("mu_g")),"LR":F(v.get("LR")),"F":F(v.get("F")),"VAL":F(v.get("VAL")),"LRpp":F(v.get("LRpp"))}
def emit_set(o,Lg,s,rd,b,true_c):
    R=Lg["R"][(s,rd,b)]
    for x,th in R["th"].items():
        o[f"N.{s}.{rd}.{b}.theta.{x}"]={"mean":F(th.get("mean")),"sd":F(th.get("sd")),"n":th.get("n"),"lb":F(th.get("lb")),"ub":F(th.get("ub")),"p":F(th.get("p"))}
    for cn in CS:
        r=true_c.get((s,rd,b,cn))
        if r is None: o[f"N.{s}.{rd}.{b}.d.{cn}"]=None; o[f"N.{s}.{rd}.{b}.d.{cn}.npp_out"]=None;continue
        o[f"N.{s}.{rd}.{b}.d.{cn}"]={"mean":F(r.get("mean")),"sd":F(r.get("sd")),"n":r.get("n"),"lb":F(r.get("lb")),"ub":F(r.get("ub")),"p":F(r.get("p"))}
        o[f"N.{s}.{rd}.{b}.d.{cn}.npp_out"]=r.get("npp")
    for sh in SHS:
        g=R["Ms"](SHARM[sh])
        o[f"N.{s}.{rd}.{b}.s.{sh}"]={"mean":F(g.get("mean")),"sd":F(g.get("sd")),"n":g.get("n"),"lo":F(g.get("lo")),"hi":F(g.get("hi")),"deg":g.get("deg"),"k":g.get("k"),"cp_lo":F(g.get("cp_lo")),"gate":g.get("gate")}
    for hn,(rl,p) in R["H"].items():
        if hn in ("I1a","I1b"): continue
        o[f"N.{s}.{rd}.{b}.h.{hn}"]={"rule":rl,"p":F(p)}
