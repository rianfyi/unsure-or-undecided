"""B H/F orchestration A: bundle, cell-info, cohort (keyspec §7-8)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.emit_legn import CS,SHS,SHARM
def legn_bundle(Lg,tc):
    bun={"c":{},"s":{},"h":{},"sm":{}}
    for (s,rd,b),R in Lg["R"].items():
        for cn in ("V0-D","V0-Db","D-V1","Db-V1b","ppD-V1","ppDb-V1b","P-D","Pb-Db","P-PD","Pb-PDb","P-PA","Pb-PAb","PA-PD","PAb-PDb","ppPA-PD","ppPAb-PDb"):
            r=tc.get((s,rd,b,cn))
            bun["c"][(s,rd,b,cn)]=(r.get("lb"),r.get("ub")) if r else (None,None)
        for sh,arm in SHARM.items():
            g=R["Ms"](arm)
            bun["s"][(s,rd,b,sh)]=g["gate"];bun["sm"][(s,rd,b,sh)]=g["mean"]
        for h,hp in R["H"].items():
            bun["h"][(s,rd,b,h)]=hp[0]
    return bun
def words_of(Lg):
    W={}
    for (s,rd,b),R in Lg["R"].items():
        for h,hp in R["H"].items():
            W.setdefault((s,rd,b),{})[h]=hp[0]
    return W
def cell_info(byc,gate_arms,fix_arms):
    """BOUNDS/matcher/abstain inputs (keyspec §7, §9 B5/B6)."""
    tot=0;cap=0;nb=0;cf=0;fx=0;ft=0
    for (a,x,e),rs in byc.items():
        if e!="contra": continue
        for r in rs:
            if x in gate_arms: tot+=1;cap+=r["_cap"];nb+=(r["_cls"] in ("neither","both"))
            if x in fix_arms: ft+=1;cf+=(r["_cls"]=="CONFLICT")
    return {"bounds":bool(tot and cap/tot>0.05),"matcher":bool(tot and nb/tot>0.05),"abstain":bool(ft and cf/ft>0.20)}
def cohort_unstable(Lg,tc,C):
    """COHORT-UNSTABLE(N6W) (keyspec §3.6)."""
    try:
        g47=[Lg["R"][("all","prim","C")]["Ms"]("PD")["gate"],Lg["R"][("all","prim","C")]["Ms"]("P")["gate"]]
        m47=(tc.get(("all","prim","C","P-PD")) or {}).get("mean")
        R=C["R"][("prim","C")]
        from analysis.arbn3.deriv_B.c23 import _sh
        g23=[_sh(R["arts"],R["use"],"PD")["gate"],_sh(R["arts"],R["use"],"P")["gate"]]
        from analysis.arbn3.deriv_B.c23 import _mk
        dd=_mk(R["arts"],R["use"],"P","PD");m23=dd.get("mean")
        if any(g!="PASS" for g in g47+g23): return False
        if m47 is None or m23 is None or m47==0 or m23==0: return False
        return bool((m47>0)!=(m23>0))
    except Exception:
        return False
def qd_assemble(o,qd,eligM,rav,write=True):
    """QD rules, hold fields, F2Q/F3 (keyspec §4.5, §8)."""
    from analysis.arbn3.deriv_B.qd_rule import qd_h,f2q_leaf,f3_leaf
    from analysis.arbn3.deriv_B.const import M25
    elN=True;elM=bool(eligM.get("final"))
    info={}
    for _b in ("C","R","A"):
        for _s in ("N","M"):
            for _qx in ("CRQ1-DA1","CRQ2-DA2","P1-PDQ1"):
                for _rd in ("prim","cap2","capx"):
                    c=qd.get((_s,_rd,_b,_qx))
                    if c is None: continue
                    n6=(_qx=="P1-PDQ1")
                    c["hold"]=bool(c.get("p") is not None and c["p"]<0.025)
                    c["hold_b"]=bool((c.get("lb") is not None and c["lb"]>M25) if n6 else (c.get("ub") is not None and c["ub"]<M25))
                    c["discord"]=bool(c["hold"]!=c["hold_b"])
                    c["rev"]=bool((c.get("ub") is not None and c["ub"]<M25) if n6 else (c.get("lb") is not None and c["lb"]>M25))
    for rd in ("prim","cap2","capx"):
        for b in ("C","R"):
            cs5=[(w,s,qd.get((s,rd,b,f"CRQ{w}-DA{w}"))) for w in (1,2) for s in (("N",) if not elM else ("N","M"))]
            cs5=[(f"{w}{s}",c) for w,s,c in cs5 if c is not None]
            gs5=[qd.get((s,rd,b,f"F_CRQ{w}"),{}).get("gate") for w in (1,2) for s in (("N",) if not elM else ("N","M"))]
            gd5=[qd.get((s,rd,b,f"F_DA{w}"),{}).get("gate") for w in (1,2) for s in (("N",) if not elM else ("N","M"))]
            rl,p=qd_h(cs5,gs5+gd5)
            if write and b=="C" and rd=="prim": o[f"Q.h.N5Q"]={"rule":rl,"p":F(p)}
            if write and b=="C": o[f"Q.{rd}.h.N5Q"]={"rule":rl,"p":F(p)}
            info[("N5Q",rd,b)]=(rl,p)
            csn=[(w,c) for w,c in [("1",qd.get(("N",rd,b,"CRQ1-DA1"))),("2",qd.get(("N",rd,b,"CRQ2-DA2")))] if c is not None]
            gsn=[qd.get(("N",rd,b,f"F_CRQ{w}"),{}).get("gate") for w in (1,2)]+[qd.get(("N",rd,b,f"F_DA{w}"),{}).get("gate") for w in (1,2)]
            rl2,p2=qd_h(csn,gsn)
            if write and b=="C" and rd=="prim": o[f"Q.h.N5Q_N"]={"rule":rl2,"p":F(p2)}
            if write and b=="C": o[f"Q.{rd}.h.N5Q_N"]={"rule":rl2,"p":F(p2)}
            info[("N5Q_N",rd,b)]=(rl2,p2)
            c6=qd.get(("N",rd,b,"P1-PDQ1"))
            g6=[qd.get(("N",rd,b,"F_PDQ1"),{}).get("gate"),qd.get(("N",rd,b,"VAL_P1"),{}).get("gate")]
            rl3,p3=qd_h([("n6",c6)] if c6 is not None else [],g6)
            if write and b=="C" and rd=="prim": o[f"Q.h.N6Q"]={"rule":rl3,"p":F(p3)}
            if write and b=="C": o[f"Q.{rd}.h.N6Q"]={"rule":rl3,"p":F(p3)}
            info[("N6Q",rd,b)]=(rl3,p3)
    F2Q,F3={},{}
    c6p=qd.get(("N","prim","C","P1-PDQ1"),{})
    gF=qd.get(("N","prim","C","F_PDQ1"),{});gV=qd.get(("N","prim","C","VAL_P1"),{})
    c6p["_c"]=gF.get("mean")
    c6p["_raw_cap2"]=bool((qd.get(("N","cap2","C","P1-PDQ1"),{}) or {}).get("ub") is not None and (qd.get(("N","cap2","C","P1-PDQ1"),{}) or {}).get("ub")<M25 and qd.get(("N","cap2","C","F_PDQ1"),{}).get("gate")=="PASS" and qd.get(("N","cap2","C","VAL_P1"),{}).get("gate")=="PASS")
    c6p["_raw_capx"]=bool((qd.get(("N","capx","C","P1-PDQ1"),{}) or {}).get("ub") is not None and (qd.get(("N","capx","C","P1-PDQ1"),{}) or {}).get("ub")<M25 and qd.get(("N","capx","C","F_PDQ1"),{}).get("gate")=="PASS" and qd.get(("N","capx","C","VAL_P1"),{}).get("gate")=="PASS")
    F2Q=f2q_leaf(c6p,gF.get("gate"),gV.get("gate"),elN,rdiv=False)
    for s in ("N","M"):
        for w in (1,2):
            c=qd.get((s,"prim","C",f"CRQ{w}-DA{w}"),{})
            g1=qd.get((s,"prim","C",f"F_CRQ{w}"),{});g2=qd.get((s,"prim","C",f"F_DA{w}"),{})
            c["_c"]=g1.get("mean")
            r2=qd.get((s,"cap2","C",f"CRQ{w}-DA{w}"),{}) or {};x2=qd.get((s,"capx","C",f"CRQ{w}-DA{w}"),{}) or {}
            c["_raw_cap2"]=bool(r2.get("lb") is not None and r2["lb"]>M25 and qd.get((s,"cap2","C",f"F_CRQ{w}"),{}).get("gate")=="PASS" and qd.get((s,"cap2","C",f"F_DA{w}"),{}).get("gate")=="PASS")
            c["_raw_capx"]=bool(x2.get("lb") is not None and x2["lb"]>M25 and qd.get((s,"capx","C",f"F_CRQ{w}"),{}).get("gate")=="PASS" and qd.get((s,"capx","C",f"F_DA{w}"),{}).get("gate")=="PASS")
            F3[(s,w)]=f3_leaf(c,g1.get("gate"),g2.get("gate"),elN if s=="N" else elM)
    return info,F2Q,F3
