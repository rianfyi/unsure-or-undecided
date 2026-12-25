"""B legS S5 premium + CORE-R (keyspec §6 S5/CORE-R)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.const import M25
def pi_worlds(rows,gens,b,R):
    """N means and E twin-means of ln b_U (keyspec §6 S5)."""
    from analysis.arbn3.deriv_B.legs_cost import lcost
    N={g:[] for g in gens};E={g:[] for g in gens}
    for g in gens:
        for w in sorted(set(str(r["_w"]) for r in rows if r["_s"]=="N" and r["_gen"]==g)):
            dw=[]
            for rep in range(R):
                ru=[r for r in rows if r["_gen"]==g and str(r["_w"])==w and r["_arm"]=="U" and r.get("rep",0)==rep]
                if ru and lcost(ru[0],b,"prim")>0: dw.append(math.log(lcost(ru[0],b,"prim")))
            if dw: N[g].append(float(np.mean(dw)))
        for w in sorted(set(str(r["_w"]) for r in rows if r["_s"]=="E" and r["_gen"]==g)):
            dw=[]
            for rep in range(R):
                tv=[]
                for t in (1,2):
                    ru=[r for r in rows if r["_gen"]==g and str(r["_w"])==w and r["_arm"]=="U" and r.get("rep",0)==rep and r["_twin"]==t]
                    if ru and lcost(ru[0],b,"prim")>0: tv.append(math.log(lcost(ru[0],b,"prim")))
                if tv: dw.append(float(np.mean(tv)))
            if dw: E[g].append(float(np.mean(dw)))
    return N,E
