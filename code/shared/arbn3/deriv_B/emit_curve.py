"""B S.curve decision curve + S6 note (keyspec §6 S.CURVE/S6)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.out import F
from scipy import stats as st
def emit_curve(o,rows):
    """Threshold t = quantile(U N log-C, pN); AR/Tok over E (Appx D)."""
    arms=("U","ET-1","ET-3")
    un={g:[] for g in ("G1","G2","G3")}
    for r in rows:
        if r["_arm"]=="U" and r["_s"]=="N" and r["_C"]>0:
            if r["_gen"] in un: un[r["_gen"]].append(math.log(r["_C"]))
    pool=[x for v in un.values() for x in v]
    for x in arms:
        er=[[r for r in rows if r["_gen"]==g and r["_s"]=="E" and r["_arm"]==x] for g in ("G1","G2","G3")]
        er=[v for v in er if v]
        has=any(er) and bool(pool)
        for i in range(21):
            pn="%.2f"%(i*0.05)
            if not has:
                o[f"S.curve.{x}.{pn}"]={"ar":None,"tok":None,"lo":None,"hi":None}
                continue
            t=float(np.quantile(pool,i*0.05,method="linear"))
            iv=[];cs=[]
            for g in ("G1","G2","G3"):
                tw={}
                for r in rows:
                    if r["_gen"]!=g or r["_s"]!="E" or r["_arm"]!=x or r["_C"]<=0: continue
                    tw.setdefault(str(r["_w"]),[]).append(math.log(r["_C"]))
                    cs.append(r["_C"])
                for w,vs in tw.items():
                    iv.append(1.0 if float(np.mean(vs))<=t else 0.0)
            ar=float(np.mean(iv)) if iv else None
            tok=F(float(np.mean(cs))) if cs else None
            if iv and len(iv)>=3:
                sd=float(np.std(iv,ddof=1));se=sd/math.sqrt(len(iv)) if sd>0 else 0.0
                q=float(st.t.ppf(0.975,len(iv)-1))
                lo,hi=(ar-q*se,ar+q*se) if sd>0 else (ar,ar)
            else: lo,hi=(None,None)
            o[f"S.curve.{x}.{pn}"]={"ar":F(ar),"tok":tok,"lo":F(lo),"hi":F(hi)}
    o["S.S6.note"]="ET-3 arm adopted per REGISTRY qualification (et3 ET-3e); S6 arm custody per Appendix G."
