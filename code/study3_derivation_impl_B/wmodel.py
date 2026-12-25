"""B w2: ingest, integrity, dispatch (keyspec §1-2)."""
import json,os,re
def ld(n,p):
 import importlib.util as U
 s=U.spec_from_file_location(n,p);m=U.module_from_spec(s);s.loader.exec_module(m);return m
def twin_stored(task,key):
    """Twin from key infixes, E only (keyspec §1)."""
    m=task.get("meta",{})
    if m.get("stratum")!="E": return None
    g=m.get("generator");err="ERR"
    if g=="G1":
        a="_Ea" in key;b="_Eb" in key
        return 1 if a and not b else (2 if b and not a else err)
    if g=="G2":
        a=bool(re.search(r"-E1(-|$)",key));b=bool(re.search(r"-E2(-|$)",key))
        return 1 if a and not b else (2 if b and not a else err)
    if g=="G3":
        a="_Elo" in key;b="_Ehi" in key
        return 1 if a and not b else (2 if b and not a else err)
    return err
def run_model(base,reg,runs,M,outdir):
    import sys;sys.path.insert(0,base+"/analysis/arbn3/deriv_B")
    from analysis.arbn3.deriv_B.mod_io import read_runs,load_tasks
    from analysis.arbn3.deriv_B.wgrade import grade_legn,grade_qd,grade_stored
    from analysis.arbn3.deriv_B.out import F
    from analysis.arbn3.deriv_B.qd_full import target_key
    minfo=reg["models"][M];gpt=M in ("gptoss20b","gptoss120b");mx=minfo["max_tokens"];sub=minfo["substr"]
    clf=ld("c",base+"/analysis/arbn3/arbn_match_frozen.py");x3=ld("x",base+"/analysis/arbq2/x3_normalize.py")
    h1=ld("a",base+"/analysis/arbq/test/clean_hf1.py");h2=ld("b",base+"/analysis/arbq/test/clean_hf2.py");gr=ld("g",base+"/analysis/arbq/dev_readout/arbq_grade.py")
    o={};st={};tsk={}
    for tag,ti in minfo["tags"].items():
        Rr=ti.get("R",1);tx=load_tasks(base,ti.get("task_files",[]));tsk[tag]=tx
        if ti.get("status")!="run" or runs.get("notrun_post",{}).get(M,{}).get(tag): continue
        rows,torn,files=read_runs(runs,M,tag,base)
        o[f"in.{tag}.torn"]=torn;o[f"in.{tag}.files"]=files
        u={};dp=0;iv=0;vd=[];twerr=0;x3c=0
        for r in rows:
            if not isinstance(r.get("completion_tokens"),int): iv+=1;continue
            k=(r.get("key"),r.get("rep",0))
            if k in u: dp+=1;continue
            u[k]=r
        for k,r in u.items():
            assert r["key"] in tx,"unk";assert 0<=r.get("rep",0)<Rr,"rep";assert sub in str(r.get("model","")),"sub"
            if tag in ("legN","c23","qd","legs","legq"): assert r.get("thinking")=="on","th"
            assert not str(r["key"]).startswith("arbn3pilot_") and not str(r["key"]).startswith("arbq3pilot_")
            C=max(1,int(r["completion_tokens"]));rt=r.get("reasoning_tokens");at=r.get("answer_tokens")
            nn=(r.get("think_closed") is False or rt is None);Rv=C if nn else (max(1,int(rt)) if isinstance(rt,int) else C);Av=max(1,int(at)) if isinstance(at,int) else C
            ic=(r.get("finish_reason")=="length" or C>=mx)
            r["_C"]=C;r["_R"]=Rv;r["_A"]=Av;r["_cap"]=bool(ic);r["_task"]=tx[r["key"]]
            if tag in ("legN","c23"):
                m=r["_task"]["meta"];r["_aid"]=str(int(m["pageid"])) if tag=="legN" else "Q%03d"%int(m["question_ID"]);r["_arm"]=m["arm"];r["_edit"]=m["edit"]
                cl,ct,_=grade_legn(r,r["_task"],gpt,clf,h1,h2,x3);r["_cls"]=cl;r["_ct"]=ct
                tg=clf.classify(str(m.get("value_p%d"%int(m.get("target_k",1)))),m.get("a1",""),m.get("a2",""));r["_tgt"]=tg
                r["_fol"]=(cl==tg and not r["_cap"]);r["_val"]=(cl in ("a1","a2") and not r["_cap"])
                vd.append(r)
            else:
                m=r["_task"]["meta"];r["_gen"]=m.get("generator");r["_s"]=m.get("stratum");r["_arm"]=m.get("arm");r["_w"]=str(r["_task"].get("doc"));r["_twin"]=m.get("twin")
                if tag=="stored":
                    cl,ct=grade_stored(r,r["_task"],gpt,h1,h2,gr);r["_cls"]=cl;r["_ct"]=ct
                    try: tk=target_key(r["_task"],r["_arm"])
                    except Exception: tk=None
                    r["_key"]=tk;r["_F"]=bool(tk is not None and cl==tk and not r["_cap"]);r["_VAL"]=bool(cl in ("a","b") and not r["_cap"])
                    c2,_=gr.grade(x3.x3_normalize(h1.clean_text(r.get("text") or "") if not gpt else h2.clean_hf2_text(h1.clean_text(r.get("text") or ""))),m.get("candidates",{"a":"a","b":"b"}))
                    if (c2 or "")!=cl: x3c+=1
                elif tag=="legs":
                    cl,ct=grade_stored(r,r["_task"],gpt,h1,h2,gr);r["_cls"]=cl;r["_ct"]=ct
                elif tag=="legq":
                    if m.get("arm") in ("CR-Q-1","CR-Q-2","PD-Q-1","DA-1","DA-2","P-1"):
                        cl,ct=grade_qd(r,r["_task"],gpt,h1,h2,x3,gr)
                    else: cl,ct=grade_stored(r,r["_task"],gpt,h1,h2,gr)
                    r["_cls"]=cl;r["_ct"]=ct
                else:
                    cl,ct=grade_qd(r,r["_task"],gpt,h1,h2,x3,gr);r["_cls"]=cl;r["_ct"]=ct
                if tag in ("qd","legq"):
                    tk=target_key(r["_task"],r["_arm"]) if r["_arm"] in ("CR-Q-1","CR-Q-2","DA-1","DA-2","PD-Q-1") else None
                    r["_key"]=tk;r["_F"]=bool(tk is not None and cl==tk and not r["_cap"]);r["_VAL"]=bool(cl in ("a","b") and not r["_cap"])
                else: r["_F"]=False;r["_VAL"]=False
                tw=None
                if tag in ("stored","legq"): tw=twin_stored(r["_task"],str(r["key"]))
                elif tag=="legs":
                    tw=r["_twin"] if r["_s"]=="E" else None
                    if r["_s"]=="E" and tw is None: tw="ERR"
                if tw=="ERR": twerr+=1;continue
                r["_twin"]=tw;vd.append(r)
        exp=len(tx)*Rr;missing=max(0,exp-len(vd))
        o[f"in.{tag}.rows"]=len(rows);o[f"in.{tag}.unique"]=len(vd);o[f"in.{tag}.dups"]=dp;o[f"in.{tag}.invalid"]=iv
        cp=sum(1 for r in vd if r["_cap"])
        o[f"in.{tag}.capped"]=cp;o[f"in.{tag}.cap_ne"]=cp;o[f"in.{tag}.missing"]=missing
        o[f"R.nosplit.{tag}"]=sum(1 for r in vd if (r.get("think_closed") is False or r.get("reasoning_tokens") is None))
        o[f"R.{tag}.nosplit"]=o[f"R.nosplit.{tag}"]
        if tag in ("stored","legq","legs"): o[f"in.{tag}.twin_err"]=twerr
        if tag=="stored": o["in.stored.x3chg"]=x3c
        if gpt and tag!="stored": o[f"in.{tag}.nofinal"]=sum(1 for r in vd if "<|channel|>final<|message|>" not in str(r.get("text","")))
        st[tag]=vd
    from analysis.arbn3.deriv_B.wmodel8 import emit_all
    emit_all(base,reg,runs,M,minfo,o,st,tsk,outdir,gpt,{"clf":clf,"x3":x3,"h1":h1,"h2":h2,"gr":gr})
    from analysis.arbn3.deriv_B.wnull import fill
    fill(o,M,minfo["tags"],set(st))
    json.dump(o,open(os.path.join(outdir,f"keys_B_{M}.json"),"w"),sort_keys=True)
    return o
