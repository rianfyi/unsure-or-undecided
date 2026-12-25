"""B runA: legN/c23/P70 hyps."""
import math
from analysis.arbn3.deriv_B.legn_core import art_stats,solv_of
from analysis.arbn3.deriv_B.model_legn import run_legn
from analysis.arbn3.deriv_B.eng_legn import hyps as Hf
from analysis.arbn3.deriv_B.stats import share_gate
from analysis.arbn3.deriv_B.const import M25
def cells_of(rows):
    from collections import defaultdict
    d=defaultdict(list)
    for r in rows: d[(r["_aid"],r["_arm"],r["_edit"])].append(r)
    return d
def aid_meta(prows):
    """One (order,target_k,a1,a2,flags) per aid (keyspec §1)."""
    m={}
    for r in prows:
        a=r["_aid"];t=r["_task"]["meta"]
        m.setdefault(a,{"target_k":t.get("target_k"),"flags":t.get("flags",[])})
    return m
def build_legn(prows,R):
    aids=sorted(set(r["_aid"] for r in prows))
    byc={}
    for r in prows: byc.setdefault((r["_aid"],r["_arm"],r["_edit"]),[]).append(r)
    solv={a:solv_of(a,byc) for a in aids}
    sens=[a for a in aids if solv[a] is not None and solv[a]>=0.75]
    unsolv=len(sens)<0.75*47 if len(aids)>=47 else False
    am=aid_meta(prows)
    noarb=[a for a in aids if not (set(am.get(a,{}).get("flags",[]) or [])&{"ARB_ELSEWHERE","ARB_VISIBLE"})]
    out={}
    for s in ("all","sens","noarb"):
        use=aids if s=="all" else (sens if s=="sens" else noarb)
        for rd in ("prim","cap2","capx"):
            for b in ("C","R","A"):
                arts={}
                for a in use:
                    for x in ("V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"):
                        arts[(a,x)]=art_stats(byc,a,x,b,rd,R)
                Rb={"arts":arts,"use":use,"D":None,"SH":None,"thetas":None}
                from analysis.arbn3.deriv_B.stats import t_contrast
                th={}
                for x in ("V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"):
                    vs=[arts[(a,x)]["LR"] for a in use if arts[(a,x)]["LR"] is not None]
                    th[x]=t_contrast(vs,direc="gt")
                # Spec §3.2 "Δ(x,y): J = articles with LR(i,x), LR(i,y) defined" / §3.3 shares over defined articles:
                # each (set,reading,basis) cell binds its own arts/use (late binding read the final cell for all).
                def Mk(x,y,di="gt",_arts=arts,_use=use):
                    xs=[_arts[(a,x)]["LR"] for a in _use];ys=[_arts[(a,y)]["LR"] for a in _use]
                    J=[(u,v) for u,v in zip(xs,ys) if u is not None and v is not None]
                    vs=[u-v for u,v in J];r=t_contrast(vs,direc="lt" if di=="lt" else "gt");r["n"]=len(J);r["_vs"]=vs;return r,vs
                def Ms(x,_arts=arts,_use=use):
                    vs=[]
                    for a in _use:
                        v=_arts[(a,x)]["VAL"] if x in ("P","Pb") else _arts[(a,x)]["F"]
                        if v is not None: vs.append(v)
                    return share_gate(vs)
                Rb["D"]=Mk;Rb["SH"]=Ms;Rb["thetas"]=th
                H,I=Hf(Rb)
                out[(s,rd,b)]={"arts":arts,"th":th,"Mk":Mk,"Ms":Ms,"H":H,"I":I,"use":use}
    return {"aids":aids,"byc":byc,"solv":solv,"sens":sens,"noarb":noarb,"am":am,"unsolv":unsolv,"R":out}
