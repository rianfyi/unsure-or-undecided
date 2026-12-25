"""B legQ copy + frozen + ET-core + H6 + commit (keyspec §5)."""
import json,os,hashlib,subprocess
from analysis.arbn3.deriv_B.out import F
def sha16(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()[:16]
ARMS=("U","ET-1","ET-2","LC","DA-1","DA-2","P-1","P-2")
def build_copy(base,tasks,rows,outdir,h1,h2,x3):
    """COPY in read order, split by generator; cleaned text (keyspec §5 COPY)."""
    assert "t0" not in outdir.lower()
    tx={t["key"]:t for t in tasks}
    per={1:[],2:[],3:[]}
    seen=set()
    for r in rows:
        k=(r.get("key"),r.get("rep",0))
        if k in seen: continue
        seen.add(k)
        t=tx.get(r["key"])
        if t is None: continue
        m=t.get("meta",{})
        if m.get("arm") not in ARMS: continue
        g=m.get("generator")
        if g not in ("G1","G2","G3"): continue
        rr=dict(r)
        for kk,v in t.items():
            if kk not in rr: rr[kk]=v
        rr["text"]=x3.x3_normalize(h2.clean_hf2_text(h1.clean_text(r.get("text") or "")))
        per[int(g[1])].append(rr)
    out=[]
    for g in (1,2,3):
        p=os.path.join(outdir,f"think_G{g}.jsonl")
        with open(p,"w",encoding="utf-8") as f:
            for r in per[g]: f.write(json.dumps(r,sort_keys=True)+"\n")
        out.append(f"think_G{g}.jsonl:{sha16(p)}")
    return out
