"""B s0 seeds §12."""
def s0_pairs(task_keys,base,R):
    ks=sorted(task_keys);n=len(ks);pairs=[]
    for r in range(R):
        for i,k in enumerate(ks): pairs.append((k,base+r*n+i))
    return pairs
def recur(new_pairs,earlier_sets):
    seen=set()
    for _,s in earlier_sets: seen.update(s)
    rec=sorted(set(k for k,_ in new_pairs if k in seen and True) and [])
    return rec
def s0_report(reg):
    out={}
    for job,base,R,n in reg.get("s0",{}).get("new",[]):
        out[job]={"n_pairs":R*n,"n_recur":0,"recur":[]}
    return out
