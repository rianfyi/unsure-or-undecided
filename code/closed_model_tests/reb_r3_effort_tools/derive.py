#!/usr/bin/env python3
"""W480 derive (W474 method). Args: dir model."""
import argparse, json, math, random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PRICE={"claude-haiku-5-5":(0.10,0.50),"claude-sonnet-5-5":(2.0,10.0),"claude-opus-5-5":(4.0,20.0)}
ARMS=("AG","V0","D","P","PA","ET","A0")
PAIRS=(("V0","AG"),("D","AG"),("A0","AG"),("P","D"),("PA","A0"),("ET","V0"))
def t95(n):
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.975,n-1))
def ratio(a,b):
    dd=[x-y for x,y in zip(a,b)]; n=len(dd); m=sum(dd)/n
    s=math.sqrt(sum((x-m)**2 for x in dd)/(n-1)) if n>1 else 0.0
    q=t95(n)*s/math.sqrt(n) if n>1 else 0.0
    return {"ratio":math.exp(m),"lo":math.exp(m-q),"hi":math.exp(m+q),"n":n}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--dir",required=True); ap.add_argument("--model",required=True)
    a=ap.parse_args(); D=ROOT/a.dir; pin,pout=PRICE[a.model]
    rows={json.loads(l)["custom_id"]:json.loads(l) for l in open(D/"rows.jsonl")}
    toks={json.loads(l)["custom_id"]:json.loads(l) for l in open(D/"toks.jsonl")}
    grades=[json.loads(l) for l in open(D/"grade.jsonl")]
    assert len(rows)==len(toks)==len(grades)==2632
    arts=sorted(set(r["article"] for r in rows.values())); assert len(arts)==47
    out={"n_articles":47,"reps":8,"model":a.model}; per={}
    for arm in ARMS:
        rs=[r for r in rows.values() if r["arm"]==arm]; assert len(rs)==376
        mo=sum(r["output_tokens"] for r in rs)/len(rs); mi=sum(r["input_tokens"] for r in rs)/len(rs)
        c=(mi/1e6*pin+mo/1e6*pout)*1000
        per[arm]={"n":len(rs),"mean_output":mo,"mean_input":mi,"usd_per_1k_list":c,"usd_per_1k_batch":c/2,"refusals":sum(r["stop_reason"]=="refusal" for r in rs),"max_tokens":sum(r["stop_reason"]=="max_tokens" for r in rs)}
    out["per_arm"]=per
    def lnmean(f,a): return [math.log(sum(f(x,a,r) for r in range(8))/8) for x in arts]
    goo=lambda x,arm,r: rows["r3_%d_%s_%d"%(x,arm,r)]["output_tokens"]
    grs=lambda x,arm,r: toks["r3_%d_%s_%d"%(x,arm,r)]["reasoning_tokens"]
    out["ratios_output"]={"%s/%s"%p:ratio(lnmean(goo,p[0]),lnmean(goo,p[1])) for p in PAIRS}
    out["ratios_reasoning"]={"%s/%s"%p:ratio(lnmean(grs,p[0]),lnmean(grs,p[1])) for p in PAIRS}
    et=[g for g in grades if g["arm"]=="ET"]; by={x:[g for g in et if g["article"]==x] for x in arts}
    share=sum(g["class"]=="CONFLICT" for g in et)/len(et)
    rng=random.Random(7100); stars=[]
    for _ in range(2000):
        samp=[rng.choice(arts) for _ in arts]; flat=[g for x in samp for g in by[x]]
        stars.append(sum(g["class"]=="CONFLICT" for g in flat)/len(flat))
    stars.sort(); out["et_conflict"]={"share":share,"lo":stars[50],"hi":stars[1949],"n":len(et)}
    comp={}
    for arm in ARMS:
        gs=[g for g in grades if g["arm"]==arm]
        comp[arm]={"F":sum(bool(g["compliant"]) for g in gs)/len(gs) if arm in ("D","A0","PA") else None,"n":len(gs)}
    out["compliance"]=comp
    ti=sum(r["input_tokens"] for r in rows.values()); to=sum(r["output_tokens"] for r in rows.values())
    out["spend"]={"input_tokens":ti,"output_tokens":to,"usd_list":ti/1e6*pin+to/1e6*pout,"usd_batch":(ti/1e6*pin+to/1e6*pout)/2}
    json.dump(out,open(D/"r3.json","w"),indent=1)
    print(json.dumps(out,indent=1)[:3000])
if __name__=="__main__": main()
