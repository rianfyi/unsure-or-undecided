"""B c23 + P70 (keyspec §3.6; prespec §5 N6-W)."""
from analysis.arbn3.deriv_B.legn_core import art_stats
from analysis.arbn3.deriv_B.stats import t_contrast,share_gate
from analysis.arbn3.deriv_B.const import M25
ARMS=("D","P","PD")
def build_c23(prows,R):
    aids=sorted(set(r["_aid"] for r in prows))
    byc={}
    for r in prows: byc.setdefault((r["_aid"],r["_arm"],r["_edit"]),[]).append(r)
    out={}
    for rd in ("prim","cap2","capx"):
        for b in ("C","R","A"):
            arts={}
            for a in aids:
                for x in ARMS: arts[(a,x)]=art_stats(byc,a,x,b,rd,R)
            out[(rd,b)]={"arts":arts,"use":aids}
    return {"aids":aids,"byc":byc,"R":out}
def _mk(arts,use,x,y,di="gt"):
    xs=[arts[(a,x)]["LR"] for a in use];ys=[arts[(a,y)]["LR"] for a in use]
    J=[(u,v) for u,v in zip(xs,ys) if u is not None and v is not None]
    vs=[u-v for u,v in J]
    r=t_contrast(vs,direc="lt" if di=="lt" else "gt");r["n"]=len(J);return r
def _sh(arts,use,x):
    vs=[arts[(a,x)]["VAL"] if x=="P" else arts[(a,x)]["F"] for a in use]
    return share_gate([v for v in vs if v is not None])
def n6w23(R_):
    """N6W23 = Δ(P,PD) ≫; gates F_PD, VAL_P (keyspec §3.6)."""
    arts=R_["arts"];use=R_["use"]
    d=_mk(arts,use,"P","PD")
    g=[_sh(arts,use,"PD")["gate"],_sh(arts,use,"P")["gate"]]
    if any(g_!="PASS" for g_ in g): return ("UNTESTED",1.0)
    if d["p"] is None: return ("NOT_COMPUTABLE",1.0)
    if d["lb"] is not None and d["lb"]>M25: return ("HOLDS",d["p"])
    if d["ub"] is not None and d["ub"]<M25: return ("REVERSED",d["p"])
    return ("INCONCLUSIVE",d["p"])
def n6w70(arts,use):
    """Pooled 47+23 wording-1 contrast (keyspec §3.6)."""
    d=_mk(arts,use,"P","PD")
    g=[_sh(arts,use,"PD")["gate"],_sh(arts,use,"P")["gate"]]
    if any(g_!="PASS" for g_ in g): return ("UNTESTED",1.0)
    if d["p"] is None: return ("NOT_COMPUTABLE",1.0)
    if d["lb"] is not None and d["lb"]>M25: return ("HOLDS",d["p"])
    if d["ub"] is not None and d["ub"]<M25: return ("REVERSED",d["p"])
    return ("INCONCLUSIVE",d["p"])
