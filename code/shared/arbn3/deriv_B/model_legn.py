"""B legN run per model."""
import math
import numpy as np
from analysis.arbn3.deriv_B.legn_core import art_stats,solv_of
from analysis.arbn3.deriv_B.legn_hyp import contrast,holds_gt,rev_gt,holds_lt,rule_N
from analysis.arbn3.deriv_B.stats import share_gate,t_contrast
from analysis.arbn3.deriv_B.const import M25
ARMS=["V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"]
def run_legn(rows_by_cell,aids,R,sets=("all",)):
    res={}
    for b in ("C","R","A"):
        for rd in ("prim","cap2","capx"):
            for s in sets:
                use=aids if s=="all" else [a for a in aids if solv_of(a,rows_by_cell) is not None and (solv_of(a,rows_by_cell) or 0)>=0.75] if s=="sens" else aids
                arts={}
                for a in use:
                    for x in ARMS:
                        arts[(a,x)]=art_stats(rows_by_cell,a,x,b,rd,R)
                thetas={}
                for x in ARMS:
                    vs=[arts[(a,x)]["LR"] for a in use if arts[(a,x)]["LR"] is not None]
                    thetas[x]=t_contrast(vs,direc="gt")
                def D(x,y,di="gt"):
                    xs=[arts[(a,x)]["LR"] for a in use];ys=[arts[(a,y)]["LR"] for a in use]
                    J=[(u,v) for u,v in zip(xs,ys) if u is not None and v is not None]
                    vs=[u-v for u,v in J]
                    r=t_contrast(vs,direc="lt" if di=="lt" else "gt")
                    r["n"]=len(J)
                    return r,vs
                def SH(x):
                    vs=[arts[(a,x)]["F"] if x not in ("P","Pb") else arts[(a,x)]["VAL"] for a in use]
                    vs=[v for v in vs if v is not None]
                    # VAL arms use VAL else F
                    return share_gate(vs)
                res[(s,rd,b)]={"arts":arts,"thetas":thetas,"D":D,"SH":SH,"use":use}
    return res
