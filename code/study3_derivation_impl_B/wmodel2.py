"""B emission: legN/c23/P70 + bundle (keyspec §3, §10)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.runA import build_legn
from analysis.arbn3.deriv_B.c23 import build_c23,n6w23,n6w70
from analysis.arbn3.deriv_B.emit_legn import emit_cells,emit_arts,emit_set,ARMS,CS,SHS,SHARM
from analysis.arbn3.deriv_B.emit_legn2 import build_true_c
from analysis.arbn3.deriv_B.emit_legn3 import nspec_word,agree_shift
from analysis.arbn3.deriv_B.emit_desc import emit_desc,emit_pf10
from analysis.arbn3.deriv_B.emit_nb_c23 import nb_of,emit_c23,emit_c23_cap
def emit_legn(o,M,st,tsk,ctx):
    Lg=build_legn(st["legN"],ctx["R_legN"])
    byc=Lg["byc"];aids=Lg["aids"]
    emit_cells(o,byc,aids)
    for b in ("C","R","A"): emit_arts(o,Lg,b)
    for a,v in Lg["solv"].items(): o[f"N.solv.{a}"]=F(v)
    o["N.flagged"]=[];o["N.unsolv"]=Lg["unsolv"];o["N.UNSOLVABLE"]=bool(Lg["unsolv"])
    inc=[]
    for (a,x,e),rs in byc.items():
        if len(rs)<0.75*ctx["R_legN"]: inc.append(f"{a}|{x}|{e}")
    o["N.incomplete"]=sorted(inc)
    for s in ("all","sens","noarb"): o[f"N.n.{s}"]=len(Lg["R"][(s,"prim","C")]["use"])
    tc=build_true_c(Lg)
    for (s,rd,b) in Lg["R"]: emit_set(o,Lg,s,rd,b,tc)
    for s in ("all","sens","noarb"):
        o[f"N.{s}.prim.nspec.a"]=nspec_word(Lg,s,"V1","D","D-V1")
        o[f"N.{s}.prim.nspec.b"]=nspec_word(Lg,s,"V1b","Db","Db-V1b")
    R0=Lg["R"][("all","prim","C")]
    o["N.I1.a"]={"rule":R0["H"]["I1a"][0],"p":F(R0["H"]["I1a"][1])}
    o["N.I1.b"]={"rule":R0["H"]["I1b"][0],"p":F(R0["H"]["I1b"][1])}
    for k,v in agree_shift(Lg).items(): o[f"N.agree.{k}"]=v
    o["N.nb"]=nb_of(st["legN"],lambda r:r["_cls"],lambda r:r["_ct"])
    emit_desc(o,Lg,st["legN"]);emit_pf10(o,Lg,st["legN"],tc)
    return Lg,tc
def emit_c23p70(o,M,st,tsk,ctx,Lg=None):
    C=build_c23(st["c23"],ctx["R_c23"])
    emit_c23(o,C)
    emit_c23_cap(o,C,n6w23)
    inc=[]
    for (a,x,e),rs in C["byc"].items():
        if len(rs)<0.75*ctx["R_c23"]: inc.append(f"{a}|{x}|{e}")
    o["C23.incomplete"]=sorted(inc)
    o["C23.nb"]=nb_of(st["c23"],lambda r:r["_cls"],lambda r:r["_ct"])
    if Lg is not None and "c23" in st:
        for rd in ("prim","cap2","capx"):
            for b in ("C","R","A"):
                arts={};use=[]
                for (a,x),v in Lg["R"][("all",rd,b)]["arts"].items():
                    if x in ("P","PD"): arts[(a,x)]=v
                use.extend([a for a in Lg["aids"]])
                for (a,x),v in C["R"][(rd,b)]["arts"].items():
                    if x in ("P","PD"): arts[(f"Q{a}",x)]=v;use.append(f"Q{a}")
                from analysis.arbn3.deriv_B.c23 import _mk,_sh,n6w70
                d=_mk(arts,use,"P","PD")
                o[f"P70.{rd}.{b}.d.P-PD"]={"mean":F(d.get("mean")),"sd":F(d.get("sd")),"n":d.get("n"),"lb":F(d.get("lb")),"ub":F(d.get("ub")),"p":F(d.get("p"))}
                for shx in ("F_PD","VAL_P"):
                    g=_sh(arts,use,"PD" if shx=="F_PD" else "P")
                    o[f"P70.{rd}.{b}.s.{shx}"]={"mean":F(g.get("mean")),"sd":F(g.get("sd")),"n":g.get("n"),"lo":F(g.get("lo")),"hi":F(g.get("hi")),"deg":g.get("deg"),"k":g.get("k"),"cp_lo":F(g.get("cp_lo")),"gate":g.get("gate")}
                rl,p=n6w70(arts,use)
                o[f"P70.{rd}.{b}.h.N6W70"]={"rule":rl,"p":F(p)}
    return C
