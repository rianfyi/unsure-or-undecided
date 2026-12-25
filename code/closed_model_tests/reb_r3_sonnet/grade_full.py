#!/usr/bin/env python3
"""W478 frozen leg-N grade sonnet (Study 3 chain)."""
import json, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"analysis"/"arbn3"))
sys.path.insert(0,str(ROOT/"analysis"/"arbq2"))
import arbn_match_frozen as mf
from x3_normalize import x3_normalize
D=ROOT/"analysis/reb_r3_sonnet"
ANS=re.compile(r"ANSWER\s*:(.*)",re.IGNORECASE)
def ext(t):
    t=x3_normalize(t or ""); b=None
    for ln in t.splitlines():
        m=ANS.search(ln)
        if m: b=m.group(1)
    if b is not None: return b.strip()
    c=[l for l in t.splitlines() if l.strip()]
    return c[-1].strip() if c else ""
def side(meta):
    tv=meta["value_p1"] if meta["target_k"]==1 else meta["value_p2"]
    if tv==meta["a1"]: return "a1"
    if tv==meta["a2"]: return "a2"
    return "AMBIG"
def main():
    tasks={json.loads(l)["key"]:json.loads(l) for l in open(D/"tasks.jsonl")}
    rows=[json.loads(l) for l in open(D/"rows.jsonl")]
    out=open(D/"grade.jsonl","w")
    for r in rows:
        m=tasks["r3_%s_%s"%(r["article"],r["arm"])]["meta"]
        a=ext(r["text"]); c=mf.classify(a,m["a1"],m["a2"])
        cls={"conflict":"CONFLICT","a1":"a1","a2":"a2"}.get(c,"other")
        comp=(cls==side(m)) if r["arm"] in ("D","A0","PA") else None
        out.write(json.dumps({"custom_id":r["custom_id"],"arm":r["arm"],"article":r["article"],"rep":r["rep"],"class":cls,"answer":a[:200],"compliant":comp,"refusal":r["stop_reason"]=="refusal","capped":r["stop_reason"]=="max_tokens"})+"\n")
    print("wrote grade.jsonl %d"%len(rows))
if __name__=="__main__": main()
