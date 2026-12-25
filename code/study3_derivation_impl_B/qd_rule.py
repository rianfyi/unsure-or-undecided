"""B QD hypothesis rules + F2Q/F3 (keyspec §4.5; §8)."""
from analysis.arbn3.deriv_B.const import M25
def const_hold(r):
    return r.get("p") is not None and r["p"]<0.025
def qd_h(rule_consts,gates):
    """rule/p as §3.5: gate≠PASS→UNTESTED p=1; all hold→HOLDS; all rev→REVERSED; NA→NOT_COMPUTABLE."""
    if any(g!="PASS" for g in gates): return ("UNTESTED",1.0)
    if not rule_consts: return ("NOT_COMPUTABLE",1.0)
    ps=[c["p"] for _,c in rule_consts]
    if any(c.get("theta") is None and c.get("p") is None for _,c in rule_consts): return ("NOT_COMPUTABLE",1.0)
    if any(p is None for p in ps): return ("NOT_COMPUTABLE",1.0)
    p=max(ps)
    if all(const_hold(c) for _,c in rule_consts): return ("HOLDS",p)
    if all(bool(c.get("rev")) for _,c in rule_consts): return ("REVERSED",p)
    return ("INCONCLUSIVE",p)
def n5q_cons(w,s,cc):
    return cc.get((w,s))
def f2q_leaf(con,gate_f,gate_v,elig,unsolv=False,rdiv=False):
    lb=con.get("lb");ub=con.get("ub")
    defined=lb is not None and ub is not None
    raw=bool(defined and ub<M25 and gate_f=="PASS" and gate_v=="PASS")
    r2=con.get("_raw_cap2",False);rx=con.get("_raw_capx",False)
    withheld=bool(raw and ((not r2) or (not rx)))
    fires=bool(raw and bool(elig) and not withheld and not (rdiv is True))
    return {"defined":bool(defined),"raw":raw,"withheld":withheld,"fires":fires,"unsolv":bool(unsolv),"bound":ub,"ratio":__import__("math").exp(ub) if ub is not None else None,"c":con.get("_c"),"rdiv":rdiv}
def f3_leaf(con,gate_c,gate_d,elig,rdiv=False):
    lb=con.get("lb");ub=con.get("ub")
    defined=lb is not None and ub is not None
    raw=bool(defined and lb is not None and lb>M25 and gate_c=="PASS" and gate_d=="PASS")
    r2=con.get("_raw_cap2",False);rx=con.get("_raw_capx",False)
    withheld=bool(raw and ((not r2) or (not rx)))
    fires=bool(raw and bool(elig) and not withheld and not (rdiv is True))
    return {"defined":bool(defined),"raw":raw,"withheld":withheld,"fires":fires,"unsolv":False,"bound":lb,"ratio":__import__("math").exp(lb) if lb is not None else None,"c":con.get("_c"),"rdiv":rdiv}
