"""B COMMIT-DEMAND (keyspec §5 COMMIT-DEMAND)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
def commit_eval(rows,gens,s):
    """conf + conditional Δ(LC,DA-1) (keyspec §5)."""
    per={g:[] for g in gens}
    for r in rows:
        if r["_arm"]!="LC" or r["_s"]!=s: continue
        per[r["_gen"]].append(1.0 if (r["_cls"]=="CONFLICT" and not r["_cap"]) else 0.0)
    used={g:v for g,v in per.items() if v}
    if not used:
        return {"conf":None,"conf_lo":None,"reported":False,"theta":None,"lb":None,"ub":None}
    r=boot_share(used,{"G1":50,"G2":50,"G3":50})
    conf=r["mean"];clo=r["lo"]
    rep=bool(clo is not None and clo>=0.95)
    out={"conf":conf,"conf_lo":clo,"reported":rep,"theta":None,"lb":None,"ub":None}
    if rep:
        dl={};dr={}
        for rr in rows:
            if rr["_s"]!=s or rr["_arm"] not in ("LC","DA-1"): continue
            (dl if rr["_arm"]=="LC" else dr)[(rr["_gen"],str(rr["_w"]))]=rr["_C"]
        per2={g:[] for g in gens}
        for k,v in dl.items():
            if k in dr and v>0 and dr[k]>0: per2[k[0]].append(math.log(v)-math.log(dr[k]))
        c=boot_contrast({g:v for g,v in per2.items() if v},{"G1":50,"G2":50,"G3":50},1,0.0)
        out["theta"]=c["theta"];out["lb"]=c["lb"];out["ub"]=c["ub"]
    return out
