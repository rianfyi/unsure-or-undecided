"""B legN hyps N1-N9W,I1."""
from analysis.arbn3.deriv_B.legn_hyp import holds_gt,rev_gt,holds_lt,rule_N
def hyps_legn(R):
    D=R["D"];SH=R["SH"];T=R["thetas"]
    def g(*xs): return [SH(x)["gate"] for x in xs]
    def gg(x): return SH(x)["gate"]
    H={}
    r=T["V0"]
    h=(r["lb"] is not None and r["lb"]>0.28768207245178085);rv=(r["ub"] is not None and r["ub"]<0.28768207245178085)
    H["N1"]=("HOLDS" if h else ("REVERSED" if rv else ("NOT_COMPUTABLE" if r["p"] is None else "INCONCLUSIVE")),r["p"])
    for k,ps,gs,di in [("N2",[("V0","D","gt"),("V0","Db","gt")],["F_D","F_Db"],"gt"),]:
        pass
    return H
