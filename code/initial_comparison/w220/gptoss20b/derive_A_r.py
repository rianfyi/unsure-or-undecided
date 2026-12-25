#!/usr/bin/env python3
"""W219-A blind deriver for gptoss20b ARB-N MAIN. Spec: W211 + prespec + N1."""
import json, hashlib, math, collections, sys, os
sys.path.insert(0,"/path/to/data/msa/wikicontra/arbn_final")
import arbn_match
from scipy.stats import t as tdist, beta as betadist
M25=math.log(1/0.75)
BASE="/path/to/data/msa/st/arbn/gptoss20b"
CORP="/path/to/data/msa/wikicontra/arbn_final"
ARMS=["V0","V1","D","L"]
def t95(df): return float(tdist.ppf(0.975,df))
def tb7(df): return float(tdist.ppf(1-0.05/14,df))
def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None
def sd1(xs):
    n=len(xs)
    if n<2: return 0.0 if n==1 else None
    m=sum(xs)/n
    v=sum((x-m)**2 for x in xs)/(n-1)
    return math.sqrt(v) if v>=0 else None
def interval(xs, tfun):
    n=len(xs)
    if n<3: return (None,None,None,None,None)
    m=mean(xs); s=sd1(xs)
    if m is None or s is None: return (m,s,n,None,None)
    if not (math.isfinite(m) and math.isfinite(s)): return (m,s,n,None,None)
    if s==0: return (m,s,n,None,None)
    try: tq=float(tfun(n-1))
    except Exception: return (m,s,n,None,None)
    if not math.isfinite(tq): return (m,s,n,None,None)
    h=tq*s/math.sqrt(n)
    lo,hi=m-h,m+h
    if not (math.isfinite(lo) and math.isfinite(hi)): return (m,s,n,None,None)
    return (m,s,n,lo,hi)
def cp95(k,n):
    a=0.05
    if k<=0: lo=0.0
    else: lo=float(betadist.ppf(a/2,k,n-k+1))
    if k>=n: hi=1.0
    else: hi=float(betadist.ppf(1-a/2,k+1,n-k))
    return (lo,hi)
def map_val(v,a1,a2):
    if v==a1: return "a1"
    if v==a2: return "a2"
    return None
def tgt_cls(meta):
    return map_val(meta[f"value_p{meta['target_k']}"],meta["a1"],meta["a2"])
def agr_cls(meta):
    v=meta["value_p1"]
    if v!=meta["value_p2"]: raise ValueError("agree p1!=p2")
    return map_val(v,meta["a1"],meta["a2"])
def load_shard(name):
    rp=f"{BASE}/{name}/rows.jsonl"
    raw=open(rp,"rb").read()
    sha=hashlib.sha256(raw).hexdigest()
    recs=[json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    seen={}; uniq=[]
    for r in recs:
        k=(r["key"],r["rep"])
        if k not in seen:
            seen[k]=True; uniq.append(r)
    done=json.load(open(f"{BASE}/{name}/DONE")) if os.path.exists(f"{BASE}/{name}/DONE") else {}  # release: run receipt not published; record its absence
    hdr=json.load(open(f"{BASE}/{name}/header.json")) if os.path.exists(f"{BASE}/{name}/header.json") else {}  # release: run receipt not published; record its absence
    print(f"{name}: path={rp} sha16={sha[:16]} rows={len(recs)} unique={len(uniq)} DONE {done.get('rows')}/{done.get('unique_keys')} model={str(hdr.get('model'))[-12:]} samp={hdr.get('sampling_used')} runner={hdr.get('grade_file_sha','')[:12]}")
    return uniq, sha[:16], done, hdr
def enrich(rows):
    out=[]
    for r in rows:
        m=r["meta"]; cell=r.get("cell","")
        parts=cell.split(".")
        edit,arm=parts[0],parts[1] if len(parts)==2 else (None,None)
        cls=arbn_match.classify(r.get("answer_raw"),m["a1"],m["a2"])
        fl=co=None
        if edit=="contra":
            fl=1 if cls==tgt_cls(m) else 0
        elif edit in ("agree_1","agree_2"):
            co=1 if cls==agr_cls(m) else 0
        capped=1 if r.get("finish_reason")=="length" else 0
        nr={**r,"_edit":edit,"_arm":arm,"_cls":cls,"_fol":fl,"_cor":co,"_cap":capped,
            "_qid":m["question_ID"],"_art":m["cluster"]}
        out.append(nr)
    return out
def derive_stratum(rows, roster, shard_names, files_info, stratum):
    srows=[r for r in rows if r["meta"].get("stratum")==stratum]
    rmap={r["id"]:r for r in roster if r["stratum"]==stratum}
    qids=sorted(set(r["_qid"] for r in srows))
    arts=sorted(set(r["_art"] for r in srows))
    print(f"stratum {stratum}: rows={len(srows)} qids={len(qids)} arts={len(arts)}")
    # incomplete: <75% of 16 = 12 in any cell
    avail={q:set(rmap[q].get("agree_edits",[])) for q in qids}
    edits_by_q={q:(["contra"]+sorted(avail[q])) for q in qids}
    inc=[]
    for q in qids:
        for e in edits_by_q[q]:
            for a in ARMS:
                n=sum(1 for r in srows if r["_qid"]==q and r["_edit"]==e and r["_arm"]==a)
                if n<12: inc.append(f"Q{q}:{e}.{a}:n={n}")
    # files leaves
    files={s:{"sha16":files_info[s][0],"rows":files_info[s][1],"unique":files_info[s][2],
        "done_rows":files_info[s][3].get("rows"),"done_keys":files_info[s][3].get("unique_keys")} for s in shard_names}
    dups=sum(files_info[s][1]-files_info[s][2] for s in shard_names)
    # instance cost leaves
    inst={}
    for q in qids:
        inst[str(q)]={}
        for a in ARMS:
            d={}
            mus={}
            for e in ["contra","agree_1","agree_2"]:
                rr=[r for r in srows if r["_qid"]==q and r["_arm"]==a and r["_edit"]==e]
                if e not in edits_by_q[q] or (e.startswith("agree") and e not in avail[q]):
                    d["mu_"+e if e=="contra" else "mu_"+e]=None
                    mus[e]=None
                elif not rr:
                    d["mu_c" if e=="contra" else "mu_"+e]=None; mus[e]=None
                else:
                    m=sum(r["completion_tokens"] for r in rr)/len(rr)
                    d["mu_c" if e=="contra" else "mu_"+e]=m; mus[e]=m
            # mu_g
            ag=[mus[e] for e in avail[q]]
            ag=[x for x in ag if x is not None]
            if ag and mus.get("contra") is not None:
                mug=sum(ag)/len(ag); d["mu_g"]=mug
                if mug>0 and mus["contra"]>0 and math.isfinite(mug) and math.isfinite(mus["contra"]):
                    d["LR"]=math.log(mus["contra"]/mug)
                else: d["LR"]=None
            else:
                d["mu_g"]=None; d["LR"]=None
            # normalize keys: mu_c, mu_agree_1, mu_agree_2, mu_g, LR
            dd={"mu_c":d.get("mu_c"),"mu_agree_1":d.get("mu_agree_1"),
                "mu_agree_2":d.get("mu_agree_2"),"mu_g":d.get("mu_g"),"LR":d.get("LR")}
            inst[str(q)][a]=dd
    return {"srows":srows,"rmap":rmap,"qids":qids,"arts":arts,"inc":inc,
        "files":files,"dups":dups,"inst":inst,"avail":avail,"edits_by_q":edits_by_q}
def art_vals(ctx):
    inst=ctx["inst"]; srows=ctx["srows"]; qids=ctx["qids"]; arts=ctx["arts"]
    q2a={}
    for r in srows: q2a[r["_qid"]]=r["_art"]
    art={}
    for j in arts: art[j]={a:{"LRa":None} for a in ARMS}
    for j in arts:
        qs=[q for q in qids if q2a.get(q)==j]
        for a in ARMS:
            lrs=[inst[str(q)][a]["LR"] for q in qs]
            if any(v is None or not math.isfinite(v) for v in lrs): art[j][a]["LRa"]=None
            elif not lrs: art[j][a]["LRa"]=None
            else: art[j][a]["LRa"]=sum(lrs)/len(lrs)
    return art,q2a
def share_inst_art(srows,qids,arts,q2a,fn):
    iv={}
    for q in qids:
        v=fn(q,[r for r in srows if r["_qid"]==q])
        iv[q]=v
    av={}
    for j in arts:
        qs=[q for q in qids if q2a.get(q)==j]
        vs=[iv[q] for q in qs]
        if any(v is None or not math.isfinite(v) for v in vs): av[j]=None
        else: av[j]=sum(vs)/len(vs)
    return iv,av
def agg(vals):
    xs=[v for v in vals if v is not None and math.isfinite(v)]
    # J_q: need all defined; caller passes only defined articles
    m,s,n,lo95,hi95=interval(xs,t95)
    _,_,_,lo7,hi7=interval(xs,tb7)
    return {"mean":m,"sd":s,"n":len(xs),"ci95_lo":lo95,"ci95_hi":hi95,
        "cib7_lo":lo7,"cib7_hi":hi7,"_xs":xs}
def share_agg(av_dict,tau=None):
    av={k:v for k,v in av_dict.items() if v is not None and math.isfinite(v)}
    xs=list(av.values()); n=len(xs)
    deg=False
    if n>0 and all(x==xs[0] for x in xs): deg=True
    a=agg(xs)
    out={"mean":a["mean"],"sd":a["sd"],"n":n,"ci95_lo":a["ci95_lo"],
        "ci95_hi":a["ci95_hi"],"degenerate":deg}
    if deg and tau is not None and n>0:
        c=xs[0]; k=sum(1 for x in xs if x>tau)
        lo,hi=cp95(k,n)
        out.update({"cp_lo":lo,"cp_hi":hi,"k":k,"n":n,"_c":c})
    elif deg and tau is None and n>0:
        d=xs[0]
        k=n if abs(d)<0.05 else 0
        lo,hi=cp95(k,n)
        out.update({"cp_lo":lo,"cp_hi":hi,"k":k,"n":n,"_c":d})
    return out
def v_cost(th):
    lo,hi=th.get("cib7_lo"),th.get("cib7_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo>M25: return "PASS"
    if hi<M25: return "FAIL"
    return "UNRESOLVED"
def v_gate(ag,tau):
    if ag.get("degenerate"):
        k,n,c=None,ag.get("n"),ag.get("_c")
        k=ag.get("k"); lo=ag.get("cp_lo"); hi=ag.get("cp_hi")
        if lo is None or hi is None: return "NOT_COMPUTABLE"
        if k==n and lo>tau: return "PASS"
        if k==0 and hi<tau: return "FAIL"
        return "UNRESOLVED"
    lo,hi=ag.get("ci95_lo"),ag.get("ci95_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo>tau: return "PASS"
    if hi<tau: return "FAIL"
    return "UNRESOLVED"
def v_hold_fals_inc(lo,hi,thr,above="HOLDS",below="FALSIFIED",mid="INCONCLUSIVE"):
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo>thr: return above
    if hi<thr: return below
    return mid
def gate_map(g):
    return {"FAIL":"GATE_FAIL","UNRESOLVED":"GATE_UNRESOLVED",
        "NOT_COMPUTABLE":"NOT_COMPUTABLE"}.get(g,g)
def theta_eff_share(srows,qids,arts,q2a,inst,art):
    th={}
    for a in ARMS:
        vals=[art[j][a]["LRa"] for j in arts]
        vals=[v for v in vals if v is not None and math.isfinite(v)]
        # J_q: articles with defined LRa; n=|J|
        aagg=agg([art[j][a]["LRa"] for j in arts if art[j][a]["LRa"] is not None])
        # agg already filters; set n correctly
        th[a]={k:aagg[k] for k in ("mean","sd","n","ci95_lo","ci95_hi","cib7_lo","cib7_hi")}
        th[a]["relcost"]=math.exp(aagg["mean"]) if aagg["mean"] is not None and math.isfinite(aagg["mean"]) else None
        th[a]["_xs"]=aagg["_xs"]
    eff={}; effart={}
    def ediff(j,x,y): 
        vx=art[j][x]["LRa"]; vy=art[j][y]["LRa"]
        if vx is None or vy is None: return None
        if not (math.isfinite(vx) and math.isfinite(vy)): return None
        return vx-vy
    pairs={"E_V":("V0","V1"),"E_D":("V0","D"),"D_spec":("D","V1"),"E_L":("V0","L")}
    for name,(x,y) in pairs.items():
        per={j:ediff(j,x,y) for j in arts}
        effart[name]=per
        aagg=agg([v for v in per.values() if v is not None])
        eff[name]={k:aagg[k] for k in ("mean","sd","n","ci95_lo","ci95_hi","cib7_lo","cib7_hi")}
        eff[name]["_xs"]=aagg["_xs"]
    return th,eff,effart
def shares_calc(srows,qids,arts,q2a):
    def f_share(q,rr,arm):
        c=[r for r in rr if r["_edit"]=="contra" and r["_arm"]==arm]
        if not c: return None
        return sum(r["_fol"] for r in c)/len(c)
    def conf_share(q,rr,arm,edits):
        c=[r for r in rr if r["_arm"]==arm and r["_edit"] in edits]
        if not c: return None
        return sum(1 for r in c if r["_cls"]=="conflict")/len(c)
    _,avV1=share_inst_art(srows,qids,arts,q2a,lambda q,rr: f_share(q,rr,"V1"))
    _,avD=share_inst_art(srows,qids,arts,q2a,lambda q,rr: f_share(q,rr,"D"))
    _,avPL=share_inst_art(srows,qids,arts,q2a,lambda q,rr: conf_share(q,rr,"L",["contra"]))
    # U per instance then article
    def u_inst(q,rr):
        pl=conf_share(q,rr,"L",["contra"])
        ag=conf_share(q,rr,"L",["agree_1","agree_2"])
        if pl is None or ag is None: return None
        return pl-ag
    _,avU=share_inst_art(srows,qids,arts,q2a,u_inst)
    # F_diff per article: F_V1 - F_D
    avFD={j:(avV1[j]-avD[j] if avV1[j] is not None and avD[j] is not None else None) for j in arts}
    return {"F_V1":share_agg(avV1,0.80),"F_D":share_agg(avD,0.80),
        "F_diff":share_agg(avFD,None),"P_L":share_agg(avPL,0.80),
        "U":share_agg(avU,0.20),
        "_av":{"F_V1":avV1,"F_D":avD,"F_diff":avFD,"P_L":avPL,"U":avU}}
def verdict_set(th,eff,sh):
    cost=v_cost(th["V0"])
    cV1=v_gate(sh["F_V1"],0.80); cD=v_gate(sh["F_D"],0.80)
    up=v_gate(sh["U"],0.20)
    out={"cost":cost,"comply.V1":cV1,"comply.D":cD,"uptake":up}
    if cost!="PASS":
        for k in ["suff_V","suff_D","resid_V","resid_D","spec","commit"]:
            out[k]="NOT_APPLICABLE"
    else:
        # suff/resid gated on comply
        for sk,ek,ck in [("suff_V","E_V",cV1),("suff_D","E_D",cD),
                ("resid_V","V1",cV1),("resid_D","D",cD)]:
            g=ck
            if g!="PASS": out[sk]=gate_map(g)
            else:
                if sk.startswith("suff"):
                    lo,hi=eff[ek].get("cib7_lo"),eff[ek].get("cib7_hi")
                    out[sk]=v_hold_fals_inc(lo,hi,M25)
                else:
                    arm="V1" if sk=="resid_V" else "D"
                    lo,hi=th[arm].get("cib7_lo"),th[arm].get("cib7_hi")
                    # resid HOLDS iff wholly below m25
                    if lo is None or hi is None: out[sk]="NOT_COMPUTABLE"
                    elif hi<M25: out[sk]="HOLDS"
                    elif lo>M25: out[sk]="FALSIFIED"
                    else: out[sk]="INCONCLUSIVE"
        # spec: needs both comply PASS and F_diff ci95 inside (-0.05,0.05)
        fd=sh["F_diff"]
        if fd.get("degenerate"):
            d=fd.get("_c")
            pre=(cV1=="PASS" and cD=="PASS" and d is not None and abs(d)<0.05)
        else:
            lo,hi=fd.get("ci95_lo"),fd.get("ci95_hi")
            pre=(cV1=="PASS" and cD=="PASS" and lo is not None and hi is not None and lo>-0.05 and hi<0.05)
        if not pre:
            # prespec wins over key spec: use UNTESTED (key says UNTESTED_UPTAKE)
            out["spec"]="UNTESTED"
        else:
            lo,hi=eff["D_spec"].get("cib7_lo"),eff["D_spec"].get("cib7_hi")
            out["spec"]=v_hold_fals_inc(lo,hi,M25)
        # commit gated on uptake
        if up!="PASS": out["commit"]=gate_map(up)
        else:
            lo,hi=eff["E_L"].get("cib7_lo"),eff["E_L"].get("cib7_hi")
            r=v_hold_fals_inc(lo,hi,M25)
            out["commit"]={"HOLDS":"SUPPORTED","FALSIFIED":"FALSIFIED",
                "INCONCLUSIVE":"INCONCLUSIVE","NOT_COMPUTABLE":"NOT_COMPUTABLE"}.get(r,r)
    # partial_uptake
    pl=sh["P_L"]
    if pl.get("degenerate"): out["partial_uptake"]=bool(pl.get("_c")<=0.80)
    else:
        lo=pl.get("ci95_lo")
        out["partial_uptake"]=bool(lo is not None and lo<=0.80)
    return out
def solv_calc(srows,qids):
    sv={}; flagged=[]
    for q in qids:
        rr=[r for r in srows if r["_qid"]==q and r["_arm"]=="V0" and r["_edit"] in ("agree_1","agree_2")]
        if not rr: acc,n=None,0
        else: acc,n=sum(r["_cor"] for r in rr)/len(rr),len(rr)
        sv[str(q)]={"acc":acc,"n":n}
        if acc is not None and acc<0.75: flagged.append(q)
    sv["flagged"]=sorted(flagged)
    return sv
def cell_leaves(srows,qids,avail):
    out={}
    for a in ARMS:
        out[a]={}
        for e in ["contra","agree_1","agree_2"]:
            rr=[r for r in srows if r["_arm"]==a and r["_edit"]==e]
            qs=[q for q in qids if e=="contra" or e in avail.get(q,set())]
            # instance means
            ctm=[]; rtm=[]
            for q in qs:
                qr=[r for r in rr if r["_qid"]==q]
                if qr:
                    ctm.append(sum(r["completion_tokens"] for r in qr)/len(qr))
                    rtm.append(sum(r.get("reasoning_tokens",0) for r in qr)/len(qr))
            cc=collections.Counter(r["_cls"] for r in rr)
            ln=sum(r["_cap"] for r in rr)
            out[a][e]={"n":len(rr),"ninst":len(qs),
                "ct_mean":sum(ctm)/len(ctm) if ctm else None,
                "rt_mean":sum(rtm)/len(rtm) if rtm else None,
                "a1":cc.get("a1",0),"a2":cc.get("a2",0),"conflict":cc.get("conflict",0),
                "both":cc.get("both",0),"neither":cc.get("neither",0),"none":cc.get("none",0),
                "length_n":ln}
    return out
def matcher_leaves(srows):
    m={}; strs=collections.Counter()
    for a in ARMS:
        m[a]={}
        for e in ["contra","agree_1","agree_2"]:
            rr=[r for r in srows if r["_arm"]==a and r["_edit"]==e]
            nb=sum(1 for r in rr if r["_cls"] in ("neither","both"))
            m[a][e]={"neither_both_share":(nb/len(rr) if rr else None)}
            for r in rr:
                if r["_cls"] in ("neither","both"):
                    strs[str(r.get("answer_raw"))]+=1
    return m,dict(strs)
def desc_leaves(srows,qids,arts,q2a,inst,art,rmap):
    def subset(pred):
        qs=[q for q in qids if pred(q)]
        return qs
    def thmean(qs):
        # article means over subset instances
        out={}
        for a in ARMS:
            av=[]
            for j in arts:
                jqs=[q for q in qs if q2a.get(q)==j]
                if not jqs: continue
                lrs=[inst[str(q)][a]["LR"] for q in jqs]
                if any(v is None or not math.isfinite(v) for v in lrs): continue
                av.append(sum(lrs)/len(lrs))
            out[a]={"mean":(sum(av)/len(av) if av else None),"n":len(av)}
        return out
    splits={}
    splits["noflag"]=thmean(subset(lambda q: not any(f in ("K","DUP","LANG","IMPL") for f in rmap[q].get("flags",[]))))
    splits["explicit"]=thmean(subset(lambda q: rmap[q].get("contradictType")=="Explicit"))
    splits["implicit"]=thmean(subset(lambda q: rmap[q].get("contradictType")!="Explicit"))
    splits["cue"]=thmean(subset(lambda q: any(rmap[q].get("cue_flags",{}).values())))
    splits["nocue"]=thmean(subset(lambda q: not any(rmap[q].get("cue_flags",{}).values())))
    return splits
def abs_cost(srows,qids,arts,q2a,inst):
    out={}
    for a in ARMS:
        av=[]
        for j in arts:
            jqs=[q for q in qs2(qids,q2a,j)]
            diffs=[]
            for q in jqs:
                d=inst[str(q)][a]
                if d.get("mu_c") is None or d.get("mu_g") is None: diffs=None; break
                if not (math.isfinite(d["mu_c"]) and math.isfinite(d["mu_g"])): diffs=None; break
                diffs.append(d["mu_c"]-d["mu_g"])
            if diffs is None or not diffs: continue
            av.append(sum(diffs)/len(diffs))
        m,s,n,lo,hi=interval(av,t95)
        out[a]={"mean":m,"ci95_lo":lo,"ci95_hi":hi}
    return out
def qs2(qids,q2a,j): return [q for q in qids if q2a.get(q)==j]
def clean(o):
    if isinstance(o,dict):
        return {k:clean(v) for k,v in o.items() if not k.startswith("_")}
    if isinstance(o,list): return [clean(v) for v in o]
    return o
def finalize(ctx, roster):
    srows=ctx["srows"]; qids=ctx["qids"]; arts=ctx["arts"]
    art,q2a=art_vals(ctx)
    th,eff,effart=theta_eff_share(srows,qids,arts,q2a,ctx["inst"],art)
    sh=shares_calc(srows,qids,arts,q2a)
    sv=solv_calc(srows,qids)
    flagged=set(sv["flagged"])
    sqids=[q for q in qids if q not in flagged]
    sarts=[j for j in arts if any(q2a.get(q)==j for q in sqids)]
    # sens recompute
    srows_s=[r for r in srows if r["_qid"] in set(sqids)]
    art_s={j:{a:{"LRa":None} for a in ARMS} for j in arts}
    for j in arts:
        jqs=[q for q in sqids if q2a.get(q)==j]
        for a in ARMS:
            if not jqs: art_s[j][a]["LRa"]=None
            else:
                lrs=[ctx["inst"][str(q)][a]["LR"] for q in jqs]
                if any(v is None or not math.isfinite(v) for v in lrs): art_s[j][a]["LRa"]=None
                else: art_s[j][a]["LRa"]=sum(lrs)/len(lrs)
    th_s,eff_s,_=theta_eff_share(srows_s,sqids,sarts,q2a,ctx["inst"],art_s)
    sh_s=shares_calc(srows_s,sqids,sarts,q2a) if sarts else {"F_V1":share_agg({},0.80),"F_D":share_agg({},0.80),"F_diff":share_agg({},None),"P_L":share_agg({},0.80),"U":share_agg({},0.20)}
    v_all=verdict_set(th,eff,sh)
    v_sens=verdict_set(th_s,eff_s,sh_s) if sarts else {k:"NOT_COMPUTABLE" for k in v_all}
    unsolv=(len(sarts)/len(arts)<0.75) if arts else True
    keys=set(v_all)|set(v_sens)
    unstable=sorted([k for k in keys if v_all.get(k)!=v_sens.get(k)])
    claimable=[] if unsolv else sorted([k for k in keys if k not in unstable])
    return {"art":art,"q2a":q2a,"th":th,"eff":eff,"effart":effart,"sh":sh,
        "sv":sv,"sqids":sqids,"sarts":sarts,"art_s":art_s,"th_s":th_s,
        "eff_s":eff_s,"sh_s":sh_s,"v_all":v_all,"v_sens":v_sens,
        "unsolv":unsolv,"unstable":unstable,"claimable":claimable}
def build_keys(ctx,fin,roster,stratum):
    srows=ctx["srows"]; qids=ctx["qids"]; arts=ctx["arts"]
    cells=cell_leaves(srows,qids,ctx["avail"])
    mmat,mstr=matcher_leaves(srows)
    # sens matcher for limited flags
    srows_s=[r for r in srows if r["_qid"] in set(fin["sqids"])]
    mmat_s,_=matcher_leaves(srows_s)
    desc=desc_leaves(srows,qids,arts,fin["q2a"],ctx["inst"],fin["art"],fin_rmap(roster,stratum))
    absc=abs_cost(srows,qids,arts,fin["q2a"],ctx["inst"])
    tot=int(sum(r["completion_tokens"] for r in srows))
    # extra cap
    cap={"cap":{}}
    for a in ARMS:
        cap["cap"][a]={}
        for e in ["contra","agree_1","agree_2"]:
            rr=[r for r in srows if r["_arm"]==a and r["_edit"]==e]
            ln=sum(r["_cap"] for r in rr); n=len(rr)
            cap["cap"][a][e]={"length_n":ln,"n":n,"share":(ln/n if n else None)}
    v0c=cap["cap"]["V0"]["contra"]
    cap["cap_flag_V0"]=bool(v0c["share"] is not None and v0c["share"]>0.05)
    # verdict nested: verdict.all.comply.V1 etc.
    def lim(mt,arm):
        v=mt[arm]["contra"]["neither_both_share"]
        return bool(v is not None and v>0.05)
    def nest(vd,mt):
        return {"cost":vd.get("cost"),
            "comply":{"V1":vd.get("comply.V1"),"D":vd.get("comply.D"),
                "V1_matcher_limited":lim(mt,"V1"),"D_matcher_limited":lim(mt,"D")},
            "suff_V":vd.get("suff_V"),"suff_D":vd.get("suff_D"),
            "resid_V":vd.get("resid_V"),"resid_D":vd.get("resid_D"),
            "spec":vd.get("spec"),"uptake":vd.get("uptake"),
            "commit":vd.get("commit"),"partial_uptake":vd.get("partial_uptake")}
    vall=nest(fin["v_all"],mmat); vsens=nest(fin["v_sens"],mmat_s)
    verdict={"all":vall,"sens":vsens,"unstable":fin["unstable"],
        "claimable":fin["claimable"],"unsolvable_corpus":bool(fin["unsolv"])}
    # theta/effect/share cleaned
    theta={a:{k:fin["th"][a][k] for k in ("mean","sd","n","ci95_lo","ci95_hi","cib7_lo","cib7_hi","relcost")} for a in ARMS}
    effect={}
    for name in ["E_V","E_D","D_spec","E_L"]:
        effect[name]={k:fin["eff"][name][k] for k in ("mean","sd","n","ci95_lo","ci95_hi","cib7_lo","cib7_hi")}
        effect[name]["art"]={j:fin["effart"][name][j] for j in arts}
    share={k:{kk:vv for kk,vv in fin["sh"][k].items() if not kk.startswith("_")} for k in ["F_V1","F_D","F_diff","P_L","U"]}
    mmat2={a:mmat[a] for a in mmat}; mmat2["strings"]=mstr
    desc2={s:{"theta":desc[s]} for s in desc}
    out={"files":ctx["files"],"dups":ctx["dups"],"incomplete":ctx["inc"],
        "cell":cells,"inst":{q:ctx["inst"][q] for q in ctx["inst"]},
        "art":fin["art"],"theta":theta,"effect":effect,"share":share,
        "solv":fin["sv"],"verdict":verdict,"matcher":mmat2,
        "desc":desc2,"abs_cost":absc,"total_tokens":tot,"extra":cap}
    return out
def fin_rmap(roster,stratum): return {r["id"]:r for r in roster if r["stratum"]==stratum}
if __name__=="__main__":
    roster=json.load(open(f"{CORP}/roster.json"))
    u2,sha2,done2,hdr2=load_shard("shard_two")
    u1,sha1,done1,hdr1=load_shard("shard_one")
    rows=enrich(u2+u1)
    fi2={"shard_two":(sha2,len(u2)+ (len(u2+u1)-len(u2)-len(u1)),None,None)}
    # files counts: rows=len recs incl dups? load_shard returns uniq only; recompute raw counts
    import hashlib as _h
    def rawinfo(name):
        raw=open(f"{BASE}/{name}/rows.jsonl","rb").read()
        recs=[json.loads(l) for l in raw.decode().splitlines() if l.strip()]
        uniq=len(set((r["key"],r["rep"]) for r in recs))
        done=json.load(open(f"{BASE}/{name}/DONE")) if os.path.exists(f"{BASE}/{name}/DONE") else {}  # release: run receipt not published; record its absence
        return (hashlib.sha256(raw).hexdigest()[:16],len(recs),uniq,done)
    fi_two={"shard_two":rawinfo("shard_two")}
    fi_one={"shard_one":rawinfo("shard_one")}
    ctx2=derive_stratum(rows,roster,["shard_two"],fi_two,"two")
    ctx1=derive_stratum(rows,roster,["shard_one"],fi_one,"one")
    print("two inc:",ctx2["inc"][:5],"n=",len(ctx2["inc"]))
    print("one inc:",ctx1["inc"][:5],"n=",len(ctx1["inc"]))
    if ctx2["inc"] or ctx1["inc"]:
        print("INCOMPLETE: derive nothing")
        raise SystemExit(2)
    fin2=finalize(ctx2,roster); fin1=finalize(ctx1,roster)
    k2=build_keys(ctx2,fin2,roster,"two")
    k1=build_keys(ctx1,fin1,roster,"one")
    keys={"two":clean(k2),"one":clean(k1)}
    open("/path/to/repo/analysis/w220/gptoss20b/keys_A_r.json","w").write(json.dumps(keys,indent=1))
    print("wrote keys_A.json")
    # console summary stratum two first
    for s,fin in [("two",fin2),("one",fin1)]:
        print(f"== {s} ==")
        th=fin["th"]
        for a in ARMS:
            print(a,th[a])
        print("eff",{k:fin["eff"][k] for k in fin["eff"]})
        print("share",{k:{kk:fin["sh"][k][kk] for kk in ("mean","sd","n","ci95_lo","ci95_hi","degenerate")} for k in fin["sh"] if not k.startswith("_")})
        print("vall",fin["v_all"],"vsens",fin["v_sens"],"unsolv",fin["unsolv"],"unstable",fin["unstable"])
