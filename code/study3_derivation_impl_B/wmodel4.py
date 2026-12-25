"""B QD rules + F2Q/F3 + elig (keyspec §4.4-4.5, §8)."""
import os,json,math
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.const import M25
from analysis.arbn3.deriv_B.qd_rule import qd_h,f2q_leaf,f3_leaf
def elig_M(base,reg,M,frozen120b=None):
    """Q.elig.M from frozen H1 sources (keyspec §4.4)."""
    cut=bool(reg.get("qd_M_cut",False))
    if M=="gptoss120b":
        D=frozen120b or {}
        const={ (c.get("stratum"),c.get("arm")):c.get("bound97_5") for c in (D.get("constituents") or []) if c.get("hyp")=="H1"}
        b1=const.get(("M","DA-1"));b2=const.get(("M","DA-2"))
        rule=bool(b1 is not None and b2 is not None and b1<-M25 and b2<-M25)
        return {"rule":rule,"cut":cut,"final":bool(rule and not cut)}
    src={"qwen":("qwen_deriv_A_r2.json","qwen_deriv_B_r2.json"),"gptoss20b":("gptoss20b_deriv_A_hf2.json","gptoss20b_deriv_B_hf2.json"),"olmo7t":("olmo7t_deriv_A_r2.json","olmo7t_deriv_B_r2.json")}.get(M)
    if not src: return {"rule":False,"cut":cut,"final":False}
    A=load_src(base,src[0]);B=load_src(base,src[1])
    if A is None or B is None: return {"rule":False,"cut":cut,"final":False}
    def bd(D):
        d={(c.get("stratum"),c.get("arm")):c.get("bound97_5") for c in (D.get("constituents") or []) if c.get("hyp")=="H1"}
        return d.get(("M","DA-1")),d.get(("M","DA-2"))
    a1,a2=bd(A);c1,c2=bd(B)
    for a,c in ((a1,c1),(a2,c2)):
        if a is None or c is None: return {"rule":False,"cut":cut,"final":False}
        assert abs(a-c)<=1e-9*max(1.0,abs(a),abs(c)),"frozenAB"
    rule=bool(a1<-M25 and a2<-M25 and c1<-M25 and c2<-M25)
    return {"rule":rule,"cut":cut,"final":bool(rule and not cut)}
def load_src(base,nm):
    for p in (os.path.join(base,"analysis/arbq/test",nm),"/path/to/data/msa/mech/w417/arbq_frozen/"+nm):
        if os.path.exists(p):
            try: return json.load(open(p))
            except Exception: return None
    return None
