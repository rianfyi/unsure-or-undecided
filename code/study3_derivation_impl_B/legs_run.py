"""B legs run: S1-S5 + CORE."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.legs import binom_p,cp_ub
from analysis.arbn3.deriv_B.const import M25
def boot_tb(vals_by_g,frame,s,m):
    per={g:sorted(v) for g,v in vals_by_g.items() if v}
    r=boot_contrast(per,{"G1":frame,"G2":frame,"G3":frame},s,m)
    return r
def s1_eval(dvals):
    r=boot_tb(dvals,100,-1,0.05)
    hold=r["p"] is not None and r["p"]<0.025
    hb=(r["ub"] is not None and r["ub"]<0.05)
    harm=(r["lb"] is not None and r["lb"]>0.05)
    r["hold"]=hold;r["hold_b"]=bool(hb);r["harm"]=bool(harm);r["fail"]=bool(harm)
    r["discord"]=(hold!=bool(hb))
    return r
def sN_eval(vals,s,m,hb_fn,fail_fn):
    r=boot_tb(vals,50 if m!=0.80 else 50,s,m)
    hold=r["p"] is not None and r["p"]<0.025
    hb=hb_fn(r);fl=fail_fn(r)
    r["hold"]=hold;r["hold_b"]=bool(hb);r["fail"]=bool(fl)
    r["discord"]=(hold!=bool(hb))
    return r
