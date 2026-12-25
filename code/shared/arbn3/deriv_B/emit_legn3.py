"""B nspec/I1/agree/nb/desc/pf10 (keyspec §3.5-3.6, §9)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.stats import t_contrast,share_gate
from analysis.arbn3.deriv_B.const import M25
def nspec_word(Lg,s,x1,x2,cx):
    """N-SPEC wording {rule,p}: v3.3 declares the template + word domain but no computation (§10 EXISTENCE: emit NOT_COMPUTABLE)."""
    return {"rule":"NOT_COMPUTABLE","p":None}
def agree_shift(Lg):
    """AGREE-SHIFT + DENOMINATOR-SENSITIVE (keyspec §3.5)."""
    from analysis.arbn3.deriv_B.stats import t_contrast as tc
    R=Lg["R"][("all","prim","C")]
    arts=R["arts"];use=R["use"];out={}
    for pair,x,ref in (("PA-P","PA","P"),("PAb-Pb","PAb","Pb"),("PA-PD","PA","PD"),("PAb-PDb","PAb","PDb")):
        vs=[]
        for a in use:
            gx=arts[(a,x)]["mu_g"];gr=arts[(a,ref)]["mu_g"]
            if gx and gr and gx>0 and gr>0: vs.append(math.log(gx/gr))
        r=tc(vs,direc="gt")
        sens=False
        if r["lb"] is not None and (r["ub"]< -M25/2 or r["lb"]>M25/2):
            vs2=[]
            for a in use:
                cx=arts[(a,x)]["mu_c"];cr=arts[(a,ref)]["mu_c"]
                if cx and cr and cx>0 and cr>0: vs2.append(math.log(cx)-math.log(cr))
            r2=tc(vs2,direc="gt")
            w1=(r["lb"]>M25) if r["lb"] is not None else None
            w2=(r2["lb"]>M25) if r2["lb"] is not None else None
            sens=bool(w1!=w2)
        out[pair]={"mean":F(r.get("mean")),"lb":F(r.get("lb")),"ub":F(r.get("ub")),"sens":bool(sens)}
    return out
