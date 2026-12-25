"""B rows: REGISTRY/RUNS readers, identity, costs."""
import json,os,hashlib
def sha_full(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def load_registry(p): return json.load(open(p))
def load_runs(p): return json.load(open(p))
def read_rows_file(path):
    torn=0;parsed=[]
    with open(path,encoding="utf-8") as f:
        for ln in f:
            if not ln.strip(): continue
            try: parsed.append(json.loads(ln))
            except Exception: torn+=1
    return parsed,torn
def costs(row):
    c=row.get("completion_tokens");r=row.get("reasoning_tokens",None)
    a=row.get("answer_tokens",None)
    C=max(1,int(c)) if isinstance(c,int) else None
    nosplit=(row.get("think_closed",None) is False or "reasoning_tokens" not in row or row.get("reasoning_tokens") is None)
    if nosplit: R=C
    else: R=max(1,int(r)) if isinstance(r,int) else C
    A=max(1,int(a)) if isinstance(a,int) else C
    cap=(row.get("finish_reason")=="length" or (isinstance(c,int) and c>=row.get("_max",10**18)))
    return C,R,A,nosplit,cap
def dedup(rows):
    seen={};dups=0;invalid=0;uniq=[]
    for r in rows:
        c=r.get("completion_tokens")
        if not isinstance(c,int): invalid+=1;continue
        k=(r.get("key"),r.get("rep",0))
        if k in seen: dups+=1;continue
        seen[k]=r;uniq.append(r)
    return uniq,dups,invalid
def task_index(task_paths):
    idx={}
    for tp in task_paths:
        with open(tp,encoding="utf-8") as f:
            for ln in f:
                if not ln.strip(): continue
                t=json.loads(ln);idx[t["key"]]=t
    return idx
