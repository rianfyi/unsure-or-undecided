#!/usr/bin/env python3
"""W219 ARB-N blind deriver A for k2h7b. Spec: W211 key spec; prespec wins on conflict."""
import json, hashlib, math, collections, sys, os
sys.path.insert(0,"/path/to/data/msa/wikicontra/arbn_final")
import arbn_match
from scipy.stats import t as tdist, beta as bdist
M="k2h7b"; BASE=f"/path/to/data/msa/st/arbn/{M}"
CORP="/path/to/data/msa/wikicontra/arbn_final"
OUT="/path/to/repo/analysis/w220/k2h7b/keys_A_r.json"
mh=hashlib.sha256(open(f"{CORP}/arbn_match.py",'rb').read()).hexdigest()
assert mh.startswith("b8735393"), mh
ARMS=["V0","V1","D","L"]; M25=math.log(1/0.75)
def mean(v):
    return sum(v)/len(v) if v else None
def sd1(v):
    n=len(v); m=mean(v)
    return math.sqrt(sum((x-m)**2 for x in v)/(n-1)) if n>=2 else 0.0
def t_int(vals,q):
    n=len(vals)
    if n<3: return None
    m=mean(vals); s=sd1(vals)
    if not all(math.isfinite(x) for x in vals+[m,s]): return None
    if s==0: return None
    qq=tdist.ppf(q,n-1)
    h=qq*s/math.sqrt(n)
    return (m,s,n,m-h,m+h)
def ci95(vals):
    r=t_int(vals,0.975); return r
def cib7(vals):
    r=t_int(vals,1-0.05/14); return r
def cp(k,n):
    if n<=0: return (None,None)
    lo=bdist.ppf(0.025,k,n-k+1) if k>0 else 0.0
    hi=bdist.ppf(0.975,k+1,n-k) if k<n else 1.0
    return (float(lo),float(hi))
def map12(v,a1,a2):
    if v==a1: return "a1"
    if v==a2: return "a2"
    c=arbn_match.classify(v,a1,a2)
    return c if c in ("a1","a2") else None
# load rows shard_one, shard_two (name order), dedup keep first
SHARDS=["shard_one","shard_two"]
rows_all=[]; seen=set(); dups=0
files={}
for sh in SHARDS:
    rp=f"{BASE}/{sh}/rows.jsonl"
    h=hashlib.sha256(open(rp,'rb').read()).hexdigest()
    rec=[]; su=set()
    for line in open(rp):
        d=json.loads(line); rec.append(d)
        k=(d["key"],d["rep"])
        if k in seen: dups+=1
        else: seen.add(k); su.add(k); rows_all.append(d)
    done=json.load(open(f"{BASE}/{sh}/DONE")) if os.path.exists(f"{BASE}/{sh}/DONE") else {}  # release: run receipt not published; record its absence
    files[sh]={"sha16":h[:16],"rows":len(rec),"unique":len({(d["key"],d["rep"]) for d in rec}),"done_rows":done.get("rows"),"done_keys":done.get("unique_keys"),"done_sha16":str(done.get("sha256"))[:16]}
print(json.dumps(files,indent=1),"\ndups=",dups)
MAXTOK={}
for sh in SHARDS:
    MAXTOK[sh]=(json.load(open(f"{BASE}/{sh}/header.json")) if os.path.exists(f"{BASE}/{sh}/header.json") else {}).get("max_tokens",61440)  # release: run receipt not published; record its absence
def maxtok_of(rkey):
    return 61440
# enrich rows
UNMAP=[]
for r in rows_all:
    mt=r["meta"] if isinstance(r.get("meta"),dict) else json.loads(r["meta"])
    r["_m"]=mt; r["_qid"]=mt["question_ID"]; r["_art"]=mt["cluster"]
    r["_st"]=mt["stratum"]; r["_a1"]=mt["a1"]; r["_a2"]=mt["a2"]
    cell=r.get("cell") or ""
    e,a=cell.split("."); r["_edit"]=e; r["_arm"]=a
    r["_cls"]=arbn_match.classify(r.get("answer_raw"),mt["a1"],mt["a2"])
    r["_cap"]=1 if (r.get("finish_reason")=="length" or (r.get("completion_tokens",0)>=61440)) else 0
# INCOMPLETE: <75% of 16 in any cell -> stop
incomplete=[]
by_inst=collections.defaultdict(list)
for r in rows_all: by_inst[(r["_st"],r["_qid"],r["_arm"],r["_edit"])].append(r)
seen_inst=set((r["_st"],r["_qid"]) for r in rows_all)
for (st,q) in seen_inst:
    ag=set()
    for r in rows_all:
        if r["_st"]==st and r["_qid"]==q: ag=set(r["_m"]["agree_edits"]); break
    for a in ARMS:
        for e in (["contra"]+sorted(ag)):
            if len(by_inst.get((st,q,a,e),[]))<12: incomplete.append(f"{st}.Q{q}.{a}.{e}:{len(by_inst.get((st,q,a,e),[]))}")
print("incomplete=",incomplete)
assert not incomplete, "INCOMPLETE RULE FIRES"
# per-instance maps
from collections import defaultdict
inst_rows=defaultdict(list)
for r in rows_all: inst_rows[(r["_st"],r["_qid"],r["_arm"])].append(r)
ag_of={}
for (st,q,a),rl in inst_rows.items(): ag_of[(st,q)]=sorted(rl[0]["_m"]["agree_edits"])
INST={}  # (st,q,arm) -> dict mu_c, mu_agree_1/2, mu_g, LR
for (st,q,a),rl in inst_rows.items():
    d={}
    for e in ("contra","agree_1","agree_2"):
        rr=[x for x in rl if x["_edit"]==e]
        d[e]=mean([x["completion_tokens"] for x in rr]) if rr else None
    mu_c=d["contra"]; ag=ag_of[(st,q)]
    mus=[d[e] for e in ag if d[e] is not None]
    mu_g=mean(mus) if len(mus)==len(ag) and mus else None
    LR=None
    if mu_c and mu_g and mu_c>0 and mu_g>0: LR=math.log(mu_c/mu_g)
    INST[(st,q,a)]={"mu_c":mu_c,"mu_agree_1":d["agree_1"],"mu_agree_2":d["agree_2"],"mu_g":mu_g,"LR":LR}
print("instances=",len(INST))
# per-row target/agreed mapping (exact then classify fallback); unmappable rows excluded from shares
for r in rows_all:
    mt=r["_m"]
    if r["_edit"]=="contra":
        tv=mt[f"value_p{mt['target_k']}"]
        tc=map12(tv,mt["a1"],mt["a2"])
        r["_tcls"]=tc
        if tc is None and f"contra Q{r['_qid']}" not in UNMAP: UNMAP.append(f"contra Q{r['_qid']}")
        r["_fol"]=0 if tc is None else (1 if r["_cls"]==tc else 0)
        r["_map_ok"]=tc is not None
    else:
        av=mt["value_p1"]
        ac=map12(av,mt["a1"],mt["a2"])
        r["_acls"]=ac
        if ac is None and f"agree Q{r['_qid']}" not in UNMAP: UNMAP.append(f"agree Q{r['_qid']}")
        r["_cor"]=0 if ac is None else (1 if r["_cls"]==ac else 0)
        r["_map_ok"]=ac is not None
print("unmappable=",UNMAP)
# instance shares (mappable rows only; unmappable excluded from denominator)
FS={}  # (st,q,arm,kind)
for (st,q,a),rl in inst_rows.items():
    rc=[x for x in rl if x["_edit"]=="contra" and x["_map_ok"]]
    f=mean([x["_fol"] for x in rc]) if rc else None
    FS[(st,q,a,"F")]=f
for (st,q,a),rl in inst_rows.items():
    lc=[x for x in rl if x["_edit"]=="contra"]
    la=[x for x in rl if x["_edit"].startswith("agree")]
    FS[(st,q,a,"Pc")]=mean([1 if x["_cls"]=="conflict" else 0 for x in lc]) if lc else None
    FS[(st,q,a,"Pa")]=mean([1 if x["_cls"]=="conflict" else 0 for x in la]) if la else None
print("shares inst done")
# article values
ARTS={}  # (st,art,arm) -> LRa ; Q2A map
Q2A={}
for (st,q) in ag_of:
    a=next(r["_art"] for r in rows_all if r["_st"]==st and r["_qid"]==q)
    Q2A[(st,q)]=a
for st in ("two","one"):
    arts=set(a for (s,q),a in Q2A.items() if s==st)
    for art in arts:
        for arm in ARMS:
            allq=[q for (s,q) in Q2A if s==st and Q2A[(s,q)]==art]
            vs=[INST[(st,q,arm)]["LR"] for q in allq]
            ARTS[(st,art,arm)]=mean(vs) if all(v is not None and math.isfinite(v) for v in vs) else None
# article shares
ASH={}  # (st,art,kind) kinds: FV1,FD,Fdiff,PL,U
for st in ("two","one"):
    arts=set(a for (s,q),a in Q2A.items() if s==st)
    for art in arts:
        qs=[q for (s,q) in Q2A if s==st and Q2A[(s,q)]==art]
        v1=[FS[(st,q,"V1","F")] for q in qs]; vd=[FS[(st,q,"D","F")] for q in qs]
        v1=[x for x in v1 if x is not None]; vd=[x for x in vd if x is not None]
        ASH[(st,art,"FV1")]=mean(v1) if len(v1)==len(qs) else None
        ASH[(st,art,"FD")]=mean(vd) if len(vd)==len(qs) else None
        if ASH[(st,art,"FV1")] is not None and ASH[(st,art,"FD")] is not None:
            ASH[(st,art,"Fdiff")]=ASH[(st,art,"FV1")]-ASH[(st,art,"FD")]
        else: ASH[(st,art,"Fdiff")]=None
        pc=[FS[(st,q,"L","Pc")] for q in qs]; pa=[FS[(st,q,"L","Pa")] for q in qs]
        pc=[x for x in pc if x is not None]; pa=[x for x in pa if x is not None]
        ASH[(st,art,"PL")]=mean(pc) if len(pc)==len(qs) else None
        if len(pc)==len(qs) and len(pa)==len(qs):
            ASH[(st,art,"U")]=mean(pc)-mean(pa)
        else: ASH[(st,art,"U")]=None
print("articles done")
# solvability: correct share over instance V0 agree rows
SOLV={}
for (st,q) in ag_of:
    rl=[r for r in rows_all if r["_st"]==st and r["_qid"]==q and r["_arm"]=="V0" and r["_edit"].startswith("agree")]
    rm=[x for x in rl if x["_map_ok"]]
    if not rm: SOLV[(st,q)]={"acc":None,"n":len(rl)}
    else: SOLV[(st,q)]={"acc":mean([x["_cor"] for x in rm]),"n":len(rm)}
FLAGGED=set((st,q) for (st,q),v in SOLV.items() if v["acc"] is not None and v["acc"]<0.75)
print("flagged=",sorted([f"Q{q}" for (s,q) in FLAGGED]))
def agg(vals):
    vals=[v for v in vals if v is not None and math.isfinite(v)]
    if not vals: return {"mean":None,"sd":None,"n":0,"ci95_lo":None,"ci95_hi":None,"cib7_lo":None,"cib7_hi":None}
    m=mean(vals); s=sd1(vals); n=len(vals)
    a=ci95(vals); b=cib7(vals)
    return {"mean":m,"sd":s,"n":n,"ci95_lo":a[3] if a else None,"ci95_hi":a[4] if a else None,"cib7_lo":b[3] if b else None,"cib7_hi":b[4] if b else None}
def share_agg(vals,tau):
    vals=[v for v in vals if v is not None and math.isfinite(v)]
    n=len(vals)
    base={"mean":mean(vals) if vals else None,"sd":sd1(vals) if vals else None,"n":n,"ci95_lo":None,"ci95_hi":None,"degenerate":False,"cp_lo":None,"cp_hi":None,"k":None}
    if not vals: return base
    if all(v==vals[0] for v in vals):
        base["degenerate"]=True
        k=sum(1 for v in vals if v>tau); lo,hi=cp(k,n)
        base.update({"k":k,"n":n,"cp_lo":lo,"cp_hi":hi})
        return base
    a=ci95(vals)
    if a: base.update({"ci95_lo":a[3],"ci95_hi":a[4]})
    return base
print("solv done")
def gate(lo,hi,tau,deg=None):
    if deg is not None: lo,hi=deg
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo>tau: return "PASS"
    if hi<tau: return "FAIL"
    return "UNRESOLVED"
def eff_rule(lo,hi,thr,direc):
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if direc=="above":
        if lo>thr: return "HOLDS"
        if hi<thr: return "FALSIFIED"
        return "INCONCLUSIVE"
    if hi<thr: return "HOLDS"
    if lo>thr: return "FALSIFIED"
    return "INCONCLUSIVE"
def verdicts_for(st,keep_q):
    arts=sorted(set(a for (s,q),a in Q2A.items() if s==st and (s,q) in keep_q))
    def LRa(arm): return [ARTS[(st,a,arm)] for a in arts]
    def EV(): return [ARTS[(st,a,"V0")]-ARTS[(st,a,"V1")] if ARTS[(st,a,"V0")] is not None and ARTS[(st,a,"V1")] is not None else None for a in arts]
    def ED(): return [ARTS[(st,a,"V0")]-ARTS[(st,a,"D")] if ARTS[(st,a,"V0")] is not None and ARTS[(st,a,"D")] is not None else None for a in arts]
    def DS(): return [ARTS[(st,a,"D")]-ARTS[(st,a,"V1")] if ARTS[(st,a,"D")] is not None and ARTS[(st,a,"V1")] is not None else None for a in arts]
    def EL(): return [ARTS[(st,a,"V0")]-ARTS[(st,a,"L")] if ARTS[(st,a,"V0")] is not None and ARTS[(st,a,"L")] is not None else None for a in arts]
    th={a:agg(LRa(a)) for a in ARMS}
    ef={"E_V":agg(EV()),"E_D":agg(ED()),"D_spec":agg(DS()),"E_L":agg(EL())}
    sh={"F_V1":share_agg([ASH[(st,a,"FV1")] for a in arts],0.80),"F_D":share_agg([ASH[(st,a,"FD")] for a in arts],0.80),"P_L":share_agg([ASH[(st,a,"PL")] for a in arts],0.80),"U":share_agg([ASH[(st,a,"U")] for a in arts],0.20)}
    fd=[ASH[(st,a,"Fdiff")] for a in arts if ASH[(st,a,"Fdiff")] is not None]
    sh["F_diff"]={"mean":mean(fd) if fd else None,"sd":sd1(fd) if fd else None,"n":len(fd),"ci95_lo":None,"ci95_hi":None,"degenerate":bool(fd and all(v==fd[0] for v in fd)),"cp_lo":None,"cp_hi":None,"k":None,"n2":None}
    if fd and not sh["F_diff"]["degenerate"]:
        a=ci95(fd); sh["F_diff"].update({"ci95_lo":a[3] if a else None,"ci95_hi":a[4] if a else None})
    # cost
    c=th["V0"]
    cost="NOT_COMPUTABLE" if c["cib7_lo"] is None else ("PASS" if c["cib7_lo"]>M25 else ("FAIL" if c["cib7_hi"]<M25 else "UNRESOLVED"))
    V={}
    V["cost"]=cost
    for x in ("V1","D"):
        s=sh["F_"+x]; dg=(s["cp_lo"],s["cp_hi"]) if s["degenerate"] else None
        V["comply."+x]=gate(s["ci95_lo"],s["ci95_hi"],0.80,dg)
    up=sh["U"]; dg=(up["cp_lo"],up["cp_hi"]) if up["degenerate"] else None
    V["uptake"]=gate(up["ci95_lo"],up["ci95_hi"],0.20,dg)
    if cost!="PASS":
        for k in ("suff_V","suff_D","resid_V","resid_D","spec","commit"): V[k]="NOT_APPLICABLE"
    else:
        for ek,k in (("E_V","suff_V"),("E_D","suff_D")):
            g=V["comply."+("V1" if ek=="E_V" else "D")]
            if g!="PASS": V[k]="GATE_FAIL" if g=="FAIL" else ("GATE_UNRESOLVED" if g=="UNRESOLVED" else "NOT_COMPUTABLE")
            else: V[k]=eff_rule(ef[ek]["cib7_lo"],ef[ek]["cib7_hi"],M25,"above")
        for tk,k in (("V1","resid_V"),("D","resid_D")):
            g=V["comply."+tk]
            if g!="PASS": V[k]="GATE_FAIL" if g=="FAIL" else ("GATE_UNRESOLVED" if g=="UNRESOLVED" else "NOT_COMPUTABLE")
            else: V[k]=eff_rule(th[tk]["cib7_lo"],th[tk]["cib7_hi"],M25,"below")
        g1,g2=V["comply.V1"],V["comply.D"]
        if g1=="PASS" and g2=="PASS":
            f=sh["F_diff"]
            pre=(abs(fd[0])<0.05) if (f["degenerate"] and fd) else (f["ci95_lo"] is not None and f["ci95_lo"]>-0.05 and f["ci95_hi"]<0.05)
            V["spec"]="UNTESTED" if not pre else eff_rule(ef["D_spec"]["cib7_lo"],ef["D_spec"]["cib7_hi"],M25,"above")
        else: V["spec"]="UNTESTED"
        if V["uptake"]!="PASS": V["commit"]="GATE_FAIL" if V["uptake"]=="FAIL" else ("GATE_UNRESOLVED" if V["uptake"]=="UNRESOLVED" else "NOT_COMPUTABLE")
        else:
            _r=eff_rule(ef["E_L"]["cib7_lo"],ef["E_L"]["cib7_hi"],M25,"above")
            V["commit"]="SUPPORTED" if _r=="HOLDS" else _r
    pl=sh["P_L"]
    V["partial_uptake"]=bool((pl["mean"] if pl["degenerate"] else pl["ci95_lo"]) is not None and ((pl["mean"]<=0.80) if pl["degenerate"] else (pl["ci95_lo"]<=0.80)))
    return th,ef,sh,V,arts
print("verdict fn done")
OUTJ={}
for st in ("two","one"):
    allq=set((s,q) for (s,q) in ag_of if s==st)
    sensq=set((s,q) for (s,q) in allq if (s,q) not in FLAGGED)
    thA,efA,shA,VA,artsA=verdicts_for(st,allq)
    thS,efS,shS,VS,artsS=verdicts_for(st,sensq)
    names=["cost","comply.V1","comply.D","suff_V","suff_D","resid_V","resid_D","spec","uptake","commit"]
    uns=[n for n in names if VA.get(n)!=VS.get(n)]
    nA=len(artsA); nS=len(artsS)
    unsolv=(nS<0.75*nA) if nA else True
    cl=[] if unsolv else [n for n in names if n not in uns]
    o={}
    o["files"]={s:{k:v for k,v in files[s].items()} for s in SHARDS}
    o["dups"]=dups; o["incomplete"]=incomplete; o["unmappable"]=UNMAP
    for a in ARMS:
        for e in ("contra","agree_1","agree_2"):
            rl=[r for r in rows_all if r["_st"]==st and r["_arm"]==a and r["_edit"]==e]
            if not rl: continue
            qs=set(r["_qid"] for r in rl)
            imc=[mean([x["completion_tokens"] for x in rl if x["_qid"]==q]) for q in qs]
            imr=[mean([x.get("reasoning_tokens",0) for x in rl if x["_qid"]==q]) for q in qs]
            cc=collections.Counter(x["_cls"] for x in rl)
            o[f"cell.{a}.{e}"]={"n":len(rl),"ninst":len(qs),"ct_mean":mean(imc),"rt_mean":mean(imr),"a1":cc.get("a1",0),"a2":cc.get("a2",0),"conflict":cc.get("conflict",0),"both":cc.get("both",0),"neither":cc.get("neither",0),"none":cc.get("none",0),"length_n":sum(x["_cap"] for x in rl)}
    for (s,q,arm),v in INST.items():
        if s==st: o[f"inst.Q{q:03d}.{arm}"]=v
    for (s,art,arm),v in ARTS.items():
        if s==st: o[f"art.{art}.{arm}.LRa"]=v
    for a in ARMS:
        t=thA[a]; o[f"theta.{a}"]={"mean":t["mean"],"sd":t["sd"],"n":t["n"],"ci95_lo":t["ci95_lo"],"ci95_hi":t["ci95_hi"],"cib7_lo":t["cib7_lo"],"cib7_hi":t["cib7_hi"],"relcost":math.exp(t["mean"]) if t["mean"] is not None else None}
    for en in ("E_V","E_D","D_spec","E_L"):
        t=efA[en]; o[f"effect.{en}"]={"mean":t["mean"],"sd":t["sd"],"n":t["n"],"ci95_lo":t["ci95_lo"],"ci95_hi":t["ci95_hi"],"cib7_lo":t["cib7_lo"],"cib7_hi":t["cib7_hi"]}
    # per-article effects (all set)
    for a in artsA:
        v0=ARTS[(st,a,"V0")]
        for arm,en in (("V1","E_V"),("D","E_D"),("L","E_L")):
            v=ARTS[(st,a,arm)]
            o[f"effect.{en}.art.{a}"]=v0-v if v0 is not None and v is not None else None
        vd=ARTS[(st,a,"D")]; v1=ARTS[(st,a,"V1")]
        o[f"effect.D_spec.art.{a}"]=vd-v1 if vd is not None and v1 is not None else None
    for sn in ("F_V1","F_D","F_diff","P_L","U"):
        s=shA[sn]; d={"mean":s["mean"],"sd":s["sd"],"n":s["n"],"ci95_lo":s["ci95_lo"],"ci95_hi":s["ci95_hi"],"degenerate":s["degenerate"]}
        if s["degenerate"] and sn!="F_diff": d.update({"cp_lo":s["cp_lo"],"cp_hi":s["cp_hi"],"k":s["k"],"n":s["n"]})
        o[f"share.{sn}"]=d
    for (s,q),v in SOLV.items():
        if s==st: o[f"solv.Q{q:03d}"]=v
    o["solv.flagged"]=sorted([f"Q{q:03d}" for (s,q) in FLAGGED if s==st])
    for k,v in VA.items(): o[f"verdict.all.{k}"]=v
    for k,v in VS.items(): o[f"verdict.sens.{k}"]=v
    o["verdict.unsolvable_corpus"]=unsolv
    o["verdict.unstable"]=uns; o["verdict.claimable"]=cl
    OUTJ[st]=o
print("main leaves done")
for st in ("two","one"):
    o=OUTJ[st]
    for a in ARMS:
        for e in ("contra","agree_1","agree_2"):
            rl=[r for r in rows_all if r["_st"]==st and r["_arm"]==a and r["_edit"]==e]
            if not rl: continue
            nb=sum(1 for x in rl if x["_cls"] in ("neither","both"))
            o[f"matcher.{a}.{e}"]={"neither_both_share":nb/len(rl)}
            ln=sum(x["_cap"] for x in rl)
            o[f"extra.cap.{a}.{e}"]={"length_n":ln,"n":len(rl),"share":ln/len(rl)}
    v0c=[r for r in rows_all if r["_st"]==st and r["_arm"]=="V0" and r["_edit"]=="contra"]
    o["extra.cap_flag_V0"]=(sum(x["_cap"] for x in v0c)/len(v0c)>0.05) if v0c else False
    sc=collections.Counter()
    for r in rows_all:
        if r["_st"]==st and r["_cls"] in ("neither","both"): sc[str(r.get("answer_raw"))]+=1
    o["matcher.strings"]=[{"string":k,"n":v} for k,v in sorted(sc.items(),key=lambda x:-x[1])]
    for x in ("V1","D"):
        rl=[r for r in rows_all if r["_st"]==st and r["_arm"]==x and r["_edit"]=="contra"]
        nb=sum(1 for r in rl if r["_cls"] in ("neither","both"))/len(rl) if rl else 0
        o[f"verdict.all.comply.{x}_matcher_limited"]=bool(nb>0.05)
        o[f"verdict.sens.comply.{x}_matcher_limited"]=bool(nb>0.05)
    for a in ARMS:
        iv=[INST[(s,q,a)]["mu_c"]-INST[(s,q,a)]["mu_g"] for (s,q) in ag_of if s==st and INST[(s,q,a)]["mu_c"] is not None and INST[(s,q,a)]["mu_g"] is not None]
        av={}
        for art in set(Q2A[(s,q)] for (s,q) in ag_of if s==st):
            qs=[q for (s,q) in ag_of if s==st and Q2A[(s,q)]==art]
            vs=[INST[(st,q,a)]["mu_c"]-INST[(st,q,a)]["mu_g"] for q in qs if INST[(st,q,a)]["mu_c"] is not None and INST[(st,q,a)]["mu_g"] is not None]
            if len(vs)==len(qs): av[art]=mean(vs)
        t=agg(list(av.values()))
        o[f"abs_cost.{a}"]={"mean":t["mean"],"ci95_lo":t["ci95_lo"],"ci95_hi":t["ci95_hi"]}
    # desc splits
    def split_pred(tag,r):
        f=r["_m"].get("flags",[]); ct=r["_m"].get("contradictType",""); cq=r["_m"].get("cue_flags",{})
        if tag=="noflag": return not any(x in f for x in ("K","DUP","LANG","IMPL"))
        if tag=="explicit": return ct=="Explicit"
        if tag=="implicit": return ct.startswith("Implicit")
        if tag=="cue": return any(cq.values())
        if tag=="nocue": return not any(cq.values())
    for tag in ("noflag","explicit","implicit","cue","nocue"):
        for a in ARMS:
            arts2={}
            for art in set(Q2A[(s,q)] for (s,q) in ag_of if s==st):
                qs=[q for (s,q) in ag_of if s==st and Q2A[(s,q)]==art]
                qf=[q for q in qs if split_pred(tag,next(r for r in rows_all if r["_st"]==st and r["_qid"]==q))]
                vs=[INST[(st,q,a)]["LR"] for q in qf if INST[(st,q,a)]["LR"] is not None]
                if qf and len(vs)==len(qf): arts2[art]=mean(vs)
            o[f"desc.{tag}.theta.{a}"]={"mean":mean(list(arts2.values())) if arts2 else None,"n":len(arts2)}
    o["total_tokens"]=sum(r["completion_tokens"] for r in rows_all if r["_st"]==st)
json.dump(OUTJ,open(OUT,"w"),indent=1)
print("wrote",OUT)
for st in ("two","one"):
    o=OUTJ[st]
    print("==",st,"thetaV0",o["theta.V0"],"rel",o["theta.V0"]["relcost"])
    print("EV",o["effect.E_V"],"ED",o["effect.E_D"],"DS",o["effect.D_spec"],"EL",o["effect.E_L"])
    print("shares",{k:o["share."+k] for k in ("F_V1","F_D","F_diff","P_L","U")})
    print("verdict.all",{k:o["verdict.all."+k] for k in ("cost","comply.V1","comply.D","suff_V","suff_D","resid_V","resid_D","spec","uptake","commit","partial_uptake")})
    print("verdict.sens",{k:o["verdict.sens."+k] for k in ("cost","comply.V1","comply.D","suff_V","suff_D","resid_V","resid_D","spec","uptake","commit","partial_uptake")})
    print("unstable",o["verdict.unstable"],"claimable",o["verdict.claimable"],"unsolv",o["verdict.unsolvable_corpus"],"flagged",o["solv.flagged"],"unmap",o["unmappable"])
