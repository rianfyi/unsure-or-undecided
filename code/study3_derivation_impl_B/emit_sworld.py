"""B S.world leaves (keyspec §10 legs)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.legs_full import fail_of,corr_of
def emit_sworld(o,rows,tasks,xa="ET-3"):
    """E worlds only (twins; fail defined; avoids E/N doc-id overlap) (keyspec §6 S1/S4)."""
    worlds=sorted(set((r["_gen"],str(r["_w"]),r["_s"]) for r in rows if r["_s"]=="E"))
    arms=sorted(set(r["_arm"] for r in rows))
    for (g,w,s) in worlds:
        for arm in arms:
            rr=[r for r in rows if r["_gen"]==g and str(r["_w"])==w and r["_arm"]==arm]
            rx=[r for r in rows if r["_gen"]==g and str(r["_w"])==w and r["_arm"]==xa]
            ru=[r for r in rows if r["_gen"]==g and str(r["_w"])==w and r["_arm"]=="U"]
            for b in ("C","R","A"):
                if s=="E":
                    f=faile(rr,tasks,arm);fx=faile(rx,tasks,xa);fu=faile(ru,tasks,"U")
                    cs=[r["_C"] for r in rr];rsv=[r["_R"] for r in rr]
                    logC=math.log(float(np.mean(cs))) if cs and all(v>0 for v in cs) else None
                    logR=math.log(float(np.mean(rsv))) if rsv and all(v>0 for v in rsv) else None
                    tm=np.mean([math.log(r["_C"]) for r in rr if r["_C"]>0]) if rr else None
                    o[f"S.world.{w}.{arm}.{b}"]={"fail":f,"fail_x":fx,"fail_u":fu,"logC":F(logC),"logR":F(logR),"twinmean":F(float(tm)) if tm is not None else None}
                else:
                    cs=[r["_C"] for r in rr];rsv=[r["_R"] for r in rr]
                    logC=math.log(float(np.mean(cs))) if cs and all(v>0 for v in cs) else None
                    logR=math.log(float(np.mean(rsv))) if rsv and all(v>0 for v in rsv) else None
                    o[f"S.world.{w}.{arm}.{b}"]={"fail":None,"fail_x":None,"fail_u":None,"logC":F(logC),"logR":F(logR),"twinmean":None}
def faile(rr,tasks,arm):
    if not rr: return True if arm!="U" else False
    for r in rr:
        if r["_cap"]: return True
        c=r["_cls"]
        if c in ("CONFLICT","BOTH","OTHER","NONE",""): return True
        if c in ("a","b") and not corr_of(tasks,r): return True
        if c not in ("a","b"): return True
    return False
