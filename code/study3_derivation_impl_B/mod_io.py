"""B io: tasks+runs load, grade, validate."""
import json,os,sys,hashlib
def fsha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def load_registry(p): return json.load(open(p))
def load_runs(p): return json.load(open(p))
def find_task(base,nm):
    for d in [base+"/analysis/arbn3/tasks_confirm_final",base+"/analysis/arbq/test"]:
        p=os.path.join(d,nm)
        if os.path.exists(p): return p
    return None
def load_tasks(base,names):
    idx={}
    for nm in names:
        p=find_task(base,nm)
        if not p: continue
        with open(p,encoding="utf-8") as f:
            for ln in f:
                if ln.strip(): idx[json.loads(ln)["key"]]=json.loads(ln)
    return idx
def read_runs(runs,model,tag,base):
    info=runs.get("rows",{}).get(model,{}).get(tag,[])
    rows=[];torn=0;files=[]
    for e in info:
        p=e["path"]
        if not os.path.isabs(p): p=os.path.join(base,p)
        assert fsha(p)==e["sha256"],(p,"sha mismatch")
        files.append(os.path.basename(p)+":"+fsha(p)[:16])
        with open(p,encoding="utf-8") as f:
            for ln in f:
                if not ln.strip(): continue
                try: rows.append(json.loads(ln))
                except Exception: torn+=1
    return rows,torn,files
