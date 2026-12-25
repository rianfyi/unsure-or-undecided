"""B H6 per-world paired diffs + §4.2 bootstrap (keyspec §5 H6)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.const import M25
def _lncost(r,b):
    v={"C":r["_C"],"R":r["_R"],"A":r["_A"]}[b]
    return math.log(v) if v>0 else None
def _frame(tasks,gen,s):
    ws=set()
    for t in tasks.values():
        m=t.get("meta",{})
        if m.get("generator")==gen and m.get("stratum")==s and m.get("arm")=="U":
            ws.add(str(t.get("doc")))
    return ws
def h6_lists(rows,tasks,gens,b):
    """Per-gen paired R2=n_w−e_w, R3=m_w−e_w over frame worlds, arm U (keyspec §5 H6).

    e_w = mean(ln b(E twin1), ln b(E twin2)); n_w = ln b(N); m_w = ln b(M).
    Twin/rep means first; a world is used iff both sides are computable.
    """
    elog={};nlog={};mlog={}
    for r in rows:
        if r["_arm"]!="U": continue
        v=_lncost(r,b)
        if v is None: continue
        g=r["_gen"];w=str(r["_w"]);s=r["_s"];rep=r.get("rep",0)
        if s=="E" and r.get("_twin") in (1,2):
            elog.setdefault((g,w,r["_twin"]),[]).append(v)
        elif s=="N":
            nlog.setdefault((g,w),[]).append(v)
        elif s=="M":
            mlog.setdefault((g,w),[]).append(v)
    E={};Nn={};Mm={}
    for (g,w,t),vs in elog.items():
        E.setdefault((g,w),{})[t]=float(np.mean(vs))
    for (g,w),vs in nlog.items(): Nn[(g,w)]=float(np.mean(vs))
    for (g,w),vs in mlog.items(): Mm[(g,w)]=float(np.mean(vs))
    R2={g:[] for g in gens};R3={g:[] for g in gens}
    miss2=0;miss3=0
    for g in gens:
        for w in sorted(_frame(tasks,g,"E")&_frame(tasks,g,"N")):
            e=E.get((g,w));n=Nn.get((g,w))
            if e is None or n is None or 1 not in e or 2 not in e: miss2+=1;continue
            ew=float(np.mean([e[1],e[2]]))
            R2[g].append(n-ew)
        for w in sorted(_frame(tasks,g,"E")&_frame(tasks,g,"M")):
            e=E.get((g,w));m=Mm.get((g,w))
            if e is None or m is None or 1 not in e or 2 not in e: miss3+=1;continue
            ew=float(np.mean([e[1],e[2]]))
            R3[g].append(m-ew)
    return R2,R3,miss2,miss3
def h6_boot(D,fr=50):
    """§4.2 generator-cluster bootstrap on per-world diffs, s=+1 m=+m25 (keyspec §5 H6)."""
    from analysis.arbn3.deriv_B.stats import boot_contrast
    r=boot_contrast({g:v for g,v in D.items() if v},{"G1":fr,"G2":fr,"G3":fr},1,M25)
    return dict(theta=r["theta"],G1=r["G1"],G2=r["G2"],G3=r["G3"],n=r["n"],lb=r["lb"],ub=r["ub"],p=r["p"],hold=False,hold_b=False,discord=False,deg=r["deg"])
