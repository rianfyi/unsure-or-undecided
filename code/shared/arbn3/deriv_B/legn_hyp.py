"""B legN contrasts+rules."""
import math
from analysis.arbn3.deriv_B.stats import t_contrast,share_gate
from analysis.arbn3.deriv_B.const import M25
def contrast(xs,ys,direc):
    J=[(x,y) for x,y in zip(xs,ys) if x==x and y==y and math.isfinite(x) and math.isfinite(y)]
    vs=[x-y for x,y in J]
    r=t_contrast(vs,direc=direc)
    return r,vs
def holds_gt(r): return r["lb"] is not None and r["lb"]>M25
def rev_gt(r): return r["ub"] is not None and r["ub"]<M25
def holds_lt(r): return r["ub"] is not None and r["ub"]<M25
def rule_N(holds_list,rev_list,gates,ps):
    if any(g!="PASS" for g in gates): return "UNTESTED",1.0
    if any(p is None for p in ps): return "NOT_COMPUTABLE",1.0
    p=max(ps)
    if all(holds_list): return "HOLDS",p
    if all(rev_list): return "REVERSED",p
    return "INCONCLUSIVE",p
def gate_word(g): return g
