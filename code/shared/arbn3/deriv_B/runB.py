"""B runB: QD+H6+legs eval."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.qd import gate_qd
def wmap(rows,s,arm,gen,b,rd):
    d={}
    for r in rows:
        if r["_s"]!=s or r["_arm"]!=arm or r["_gen"]!=gen: continue
        if rd=="capx" and r["_cap"]: continue
        v={"C":r["_C"],"R":r["_R"],"A":r["_A"]}[b]
        if rd=="cap2" and r["_cap"]: v=2*v
        d[(gen,r["_w"])]=(v,r["_F"],r["_cap"])
    return d
def cdiff(d1,d2):
    per={"G1":[],"G2":[],"G3":[]}
    for k,(v,_,_) in d1.items():
        if k in d2:
            v2=d2[k][0]
            if v>0 and v2>0: per[k[0]].append(math.log(v)-math.log(v2))
    return per
def docon(per,s,m,fr=50):
    return boot_contrast({g:sorted(v) for g,v in per.items() if v},{"G1":fr,"G2":fr,"G3":fr},s,m)
def dogate(rows,s,arm,fr=50):
    per={"G1":[],"G2":[],"G3":[]}
    for r in rows:
        if r["_s"]==s and r["_arm"]==arm: per[r["_gen"]].append(1.0 if r["_F"] else 0.0)
    return gate_qd(per,{"G1":fr,"G2":fr,"G3":fr})
