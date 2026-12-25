"""B QD descriptives: drift/rep/stref/stgate/tokgap/desc/nb/pf10 (keyspec §4.6, §9)."""
import math
import numpy as np
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.const import M25
from analysis.arbn3.deriv_B.qd_full import QMAP
def pct_boot(vals_by_g,fr=50):
    """Percentile interval, always (keyspec §4.2)."""
    from analysis.arbn3.deriv_B.stats import boot_share
    used={g:v for g,v in vals_by_g.items() if v}
    if not used: return None,None,None,None,None,None,0
    r=boot_share(used,{"G1":fr,"G2":fr,"G3":fr})
    return r["mean"],r["G1"],r["G2"],r["G3"],r["lo"],r["hi"],r["n"]
def drift(o,run_rows,stored_rows,gens,b,tasks=None):
    """DRIFT U AGREE (keyspec §4.6; §2 every quantity on C and R, A beside)."""
    tk={"C":"_C","R":"_R","A":"_A"}[b]
    per={g:[] for g in gens};miss=0
    for g in gens:
        rw={(str(r["_w"])):r.get(tk) for r in run_rows if r["_gen"]==g and r["_s"]=="AGREE" and r["_arm"]=="U"}
        sw={(str(r["_w"])):r.get(tk) for r in stored_rows if r["_gen"]==g and r["_s"]=="AGREE" and r["_arm"]=="U"}
        for w,v in rw.items():
            if w in sw and v is not None and sw[w] is not None and v>0 and sw[w]>0: per[g].append(math.log(v)-math.log(sw[w]))
        if tasks is not None:
            fr={str(t.get("doc")) for t in (tasks or {}).values() if t.get("meta",{}).get("generator")==g and t.get("meta",{}).get("stratum")=="AGREE"}
            paired={w for w in rw if w in sw and rw[w] is not None and sw[w] is not None and rw[w]>0 and sw[w]>0}
            miss+=len(fr-paired)
    mean,G1,G2,G3,lo,hi,n=pct_boot(per)
    vals=[x for v in per.values() for x in v]
    deg=(len(vals)>0 and all(x==vals[0] for x in vals)) if vals else None
    o[f"Q.drift.{b}"]={"theta":F(mean),"G1":F(G1),"G2":F(G2),"G3":F(G3),"n":n,"miss":miss,"lb":None,"ub":None,"p":None,"lo":F(lo),"hi":F(hi),"deg":deg,"outside":bool((lo is not None and lo>M25/2) or (hi is not None and hi<-M25/2))}
def rep_stgate(o,run_rows,stored_rows,tasks,s,gens):
    """rep + stgate (keyspec §4.6)."""
    for arm,sh in (("DA-1","F"),("DA-2","F"),("P-1","VAL")):
        gs=("G2","G3") if arm.startswith("DA") else ("G1","G2","G3")
        lr={};lo={};hi={}
        rl={};sl={}
        for g in gs:
            rw={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm}
            sw={str(r["_w"]):r["_C"] for r in stored_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm}
            common=[w for w in rw if w in sw and rw[w]>0 and sw[w]>0]
            lr[g]=F(float(np.mean([math.log(rw[w])-math.log(sw[w]) for w in common]))) if common else None
            rF=[1.0 if r["_F"] else 0.0 for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm] if sh=="F" else [1.0 if r["_VAL"] else 0.0 for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm]
            sF=[1.0 if r["_F"] else 0.0 for r in stored_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm] if sh=="F" else [1.0 if r["_VAL"] else 0.0 for r in stored_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm]
            rl[g]=F(float(np.mean(rF))) if rF else None;sl[g]=F(float(np.mean(sF))) if sF else None
        per={g:[] for g in gs}
        for g in gs:
            rw={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm}
            sw={str(r["_w"]):r["_C"] for r in stored_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==arm}
            for w in rw:
                if w in sw and rw[w]>0 and sw[w]>0: per[g].append(math.log(rw[w])-math.log(sw[w]))
        _,_,_,_,l,h,_=pct_boot(per)
        mrv=[v for v in lr.values() if v is not None];mrr=[v for v in rl.values() if v is not None];mrs=[v for v in sl.values() if v is not None]
        o[f"Q.{s}.rep.{QMAP[arm]}"]={"lr":F(float(np.mean(mrv))) if mrv else None,"lo":F(l),"hi":F(h),"sh_run":F(float(np.mean(mrr))) if mrr else None,"sh_stored":F(float(np.mean(mrs))) if mrs else None}
        sg=sF_g(stored_rows,s,arm,sh,gs)
        o[f"Q.{s}.stgate.{('F_'+QMAP[arm]) if sh=='F' else 'VAL_P1'}"]=sg
def sF_g(stored_rows,s,arm,sh,gs):
    from analysis.arbn3.deriv_B.qd import gate_qd
    per={g:[] for g in gs}
    for r in stored_rows:
        if r["_s"]!=s or r["_arm"]!=arm: continue
        if r["_gen"] not in per: continue
        per[r["_gen"]].append(1.0 if (r["_F"] if sh=="F" else r["_VAL"]) else 0.0)
    used={g:v for g,v in per.items() if v}
    if not used: return {"mean":None,"lo":None,"hi":None,"gate":"NOT_COMPUTABLE"}
    r=gate_qd(used,{"G1":50,"G2":50,"G3":50})
    return {"mean":F(r["mean"]),"lo":F(r["lo"]),"hi":F(r["hi"]),"gate":r["gate"]}
def stref_tokgap(o,run_rows,stored_rows,s,gens):
    """stref (N+M) + tokgap (N only) + N.desc.P1-CRQ1 (keyspec §4.6, §9)."""
    from analysis.arbn3.deriv_B.stats import boot_contrast
    for (x,y,qq) in (("CR-Q-1","DA-1","CRQ1-DA1"),("CR-Q-2","DA-2","CRQ2-DA2"),("P-1","PD-Q-1","P1-PDQ1")):
        gs=("G2","G3") if y.startswith("DA") or x.startswith("CR") else ("G1","G2","G3")
        per={g:[] for g in gs}
        for g in gs:
            dx={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==x}
            dy={str(r["_w"]):r["_C"] for r in stored_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==y}
            for w,v in dx.items():
                if w in dy and v>0 and dy[w]>0: per[g].append(math.log(v)-math.log(dy[w]))
        c=boot_contrast({g:v for g,v in per.items() if v},{"G1":50,"G2":50,"G3":50},1,0.0)
        o[f"Q.{s}.stref.{qq}"]={"theta":F(c.get("theta")),"lb":F(c.get("lb")),"ub":F(c.get("ub"))}
    if s!="N":
        return
    for w,qq in ((1,"CRQ1-DA1"),(2,"CRQ2-DA2")):
        x=f"CR-Q-{w}";y=f"DA-{w}"
        gs=("G2","G3") if s=="N" else ("G2","G3")
        per={g:[] for g in gs}
        for g in gs:
            dx={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==x}
            dy={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]==s and r["_arm"]==y}
            for ww,v in dx.items():
                if ww in dy: per[g].append(v-dy[ww])
        _,_,_,_,l,h,_=pct_boot(per)
        mrv=[float(np.mean(v)) for v in per.values() if v]
        o[f"Q.{s}.tokgap.{qq}"]={"mean":F(float(np.mean(mrv))) if mrv else None,"lo":F(l),"hi":F(h)}
    if s=="N":
        per={g:[] for g in ("G2","G3")}
        for g in ("G2","G3"):
            dx={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]=="N" and r["_arm"]=="P-1"}
            dy={str(r["_w"]):r["_C"] for r in run_rows if r["_gen"]==g and r["_s"]=="N" and r["_arm"]=="CR-Q-1"}
            for w,v in dx.items():
                if w in dy and v>0 and dy[w]>0: per[g].append(math.log(v)-math.log(dy[w]))
        c=boot_contrast({g:v for g,v in per.items() if v},{"G1":50,"G2":50,"G3":50},1,0.0)
        o["Q.N.desc.P1-CRQ1"]={"theta":F(c.get("theta")),"lb":F(c.get("lb")),"ub":F(c.get("ub"))}
def qnb_pf10(o,run_rows,qd,tasks,uncutM=True):
    """Q.nb over N + uncut M (keyspec §9 nb; R8). No Q.pf10 (companion scope)."""
    import collections
    from analysis.arbn3.deriv_B.emit_nb_c23 import nb_of
    six=("CR-Q-1","CR-Q-2","PD-Q-1","DA-1","DA-2","P-1")
    sel=[r for r in run_rows if r["_arm"] in six and ((r["_s"]=="N") or (r["_s"]=="M" and uncutM))]
    o["Q.nb"]=nb_of(sel,lambda r:r["_cls"],lambda r:r["_ct"])
