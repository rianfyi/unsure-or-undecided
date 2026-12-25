"""B qd run: N5Q/N6Q + gates."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.qd import gate_qd
from analysis.arbn3.deriv_B.const import M25
def ln_ratio(a,b):
    import math
    if a is None or b is None or a<=0 or b<=0: return None
    return math.log(a/b)
def pair_worlds(R1,R2):
    out={}
    for k,v in R1.items():
        if k in R2 and v is not None and R2[k] is not None:
            out[k]=math.log(v)-math.log(R2[k])
    return out
def qd_contrast(wx,wy,s,m,frame):
    per={"G1":[],"G2":[],"G3":[]}
    for (g,w),v in wx.items():
        if (g,w) in wy: per[g].append(v-wy[(g,w)])
    # order by world
    for g in per: per[g]=sorted(per[g])
    # need frame order: use sorted values; bootstrap uses given order
    r=boot_contrast({g:v for g,v in per.items() if v},{"G1":frame,"G2":frame,"G3":frame},s,m)
    return r,per
def qd_gate(rows,s,arm,frame):
    per={"G1":[],"G2":[],"G3":[]}
    for r in rows:
        if r["_s"]!=s or r["_arm"]!=arm: continue
        per[r["_gen"]].append(1.0 if r["_F"] else 0.0)
    return gate_qd(per,{"G1":frame,"G2":frame,"G3":frame}),per
