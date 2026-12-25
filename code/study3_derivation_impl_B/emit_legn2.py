"""B legN contrasts table + nspec/I1/agree (keyspec §3)."""
from analysis.arbn3.deriv_B.eng_legn import _pp
from analysis.arbn3.deriv_B.stats import t_contrast
from analysis.arbn3.deriv_B.const import M25
PAIRS={"V0-D":("V0","D","gt"),"V0-Db":("V0","Db","gt"),"D-V1":("D","V1","lt"),"Db-V1b":("Db","V1b","lt"),"P-D":("P","D","gt"),"Pb-Db":("Pb","Db","gt"),"P-PD":("P","PD","gt"),"Pb-PDb":("Pb","PDb","gt"),"P-PA":("P","PA","gt"),"Pb-PAb":("Pb","PAb","gt"),"PA-PD":("PA","PD","gt"),"PAb-PDb":("PAb","PDb","gt")}
PPS={"ppD-V1":("D","V1"),"ppDb-V1b":("Db","V1b")}
PPJ={"D-V1":("D","V1","lt"),"Db-V1b":("Db","V1b","lt"),"PA-PD":("PA","PD","gt"),"PAb-PDb":("PAb","PDb","gt")}
def build_true_c(Lg):
    """{(s,rd,b,cn): {Tt + npp}} (keyspec §3.2, §10). npp = |J|-|J_PP| (J_PP empty -> n)."""
    out={}
    for (s,rd,b),R in Lg["R"].items():
        for cn,(x,y,di) in PAIRS.items():
            r,_=R["Mk"](x,y,di)
            if cn in PPJ:
                a2,b2,d2=PPJ[cn]
                rp,_=_pp({"arts":R["arts"],"use":R["use"]},a2,b2,d2)
                npp=(r.get("n") or 0)-(rp.get("n") or 0)
            else:
                npp=r.get("n")
            out[(s,rd,b,cn)]={"mean":r.get("mean"),"sd":r.get("sd"),"n":r.get("n"),"lb":r.get("lb"),"ub":r.get("ub"),"p":r.get("p"),"npp":npp}
        for cn,(x,y) in PPS.items():
            r,_=_pp({"arts":R["arts"],"use":R["use"]},x,y,"lt")
            rl,_=R["Mk"](x,y,"lt")
            out[(s,rd,b,cn)]={"mean":r.get("mean"),"sd":r.get("sd"),"n":r.get("n"),"lb":r.get("lb"),"ub":r.get("ub"),"p":r.get("p"),"npp":(rl.get("n") or 0)-(r.get("n") or 0)}
    return out
