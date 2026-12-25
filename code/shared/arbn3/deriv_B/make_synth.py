"""B synth RUNS from final tasks, fake outputs, seed 12345."""
import json,os,hashlib,random
def sh(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def load(p):
    r=[]
    with open(p,encoding="utf-8") as f:
        for ln in f:
            if ln.strip(): r.append(json.loads(ln))
    return r
def main():
    rnd=random.Random(12345);base=os.getcwd();out="/tmp/synth_B";os.makedirs(out,exist_ok=True)
    reg=json.load(open(base+"/notes/ARBN3_REGISTRY_2026-09-25.json"))
    runs={"rows":{},"final":{},"notrun_post":{}}
    def taskp(nm):
        for d in [base+"/analysis/arbn3/tasks_confirm_final",base+"/analysis/arbq/test"]:
            p=os.path.join(d,nm)
            if os.path.exists(p): return p
        raise KeyError(nm)
    jobs=[("qwen","legN",4),("qwen","c23",4),("qwen","qd",1),("qwen","stored",1),("qwen","legs",1),("gptoss120b","legq",1)]
    sub={"qwen":"2fb0debc","gptoss120b":"b5c939de"}
    for M,tag,R in jobs:
        ti=reg["models"][M]["tags"][tag];tfs=ti["task_files"]
        tasks=[]
        for nm in tfs: tasks.extend(load(taskp(nm)))
        # cap tasks for speed: use all legN/c23/qd/legs, sample stored/legq
        if tag in ("stored","legq"): tasks=tasks[:400]
        fp=os.path.join(out,f"rows_{M}_{tag}.jsonl")
        with open(fp,"w",encoding="utf-8") as f:
            for t in tasks:
                m=t.get("meta",{})
                for rep in range(R):
                    C=rnd.randint(50,2000);Rr=rnd.randint(20,C+16);Ar=rnd.randint(5,200)
                    fin="length" if rnd.random()<0.03 else "stop"
                    if tag in ("legN","c23"):
                        v=rnd.choice([m.get("a1","X"),m.get("a2","Y"),"CONFLICT"])
                        tx="r</think>\nANSWER: %s"%v
                    else:
                        c=m.get("candidates",{"a":"A","b":"B"})
                        v=rnd.choice([str(c.get("a")),str(c.get("b")),"CONFLICT"])
                        tx="ANSWER: %s"%v
                    row={"key":t["key"],"rep":rep,"text":tx,"completion_tokens":C,"reasoning_tokens":Rr,"answer_tokens":Ar,"think_closed":True,"finish_reason":fin,"model":M+"-"+sub[M]+"-synth","thinking":"on","cell":t.get("cell"),"doc":t.get("doc"),"synthetic":True}
                    f.write(json.dumps(row,sort_keys=True)+"\n")
        runs.setdefault("rows",{}).setdefault(M,{}).setdefault(tag,[]).append({"path":fp,"sha256":sh(fp)})
        runs.setdefault("final",{}).setdefault(M,{})[tag]=True
    # other models: empty final false
    for M in reg["models"]:
        runs.setdefault("final",{}).setdefault(M,{})
        runs.setdefault("rows",{}).setdefault(M,{})
    json.dump(runs,open(out+"/RUNS_synth.json","w"),sort_keys=True,indent=1)
    print("synth wrote",out)
if __name__=="__main__": main()
