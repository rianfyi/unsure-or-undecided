"""B K10 R-availability (keyspec §2 K10)."""
MED=30
def pilot_nosplit_frac(base):
    """NO-SPLIT fraction among uncapped P2 pilot rows (keyspec §2). None if no pilot rows."""
    import os,json
    tot=0;nos=0
    p=os.path.join(base,"msa/st/arbn/pilot_qwen/rows.jsonl")
    if not os.path.exists(p): return None
    with open(p,encoding="utf-8") as f:
        for ln in f:
            if not ln.strip(): continue
            try: r=json.loads(ln)
            except Exception: continue
            if r.get("finish_reason")=="length": continue
            tot+=1
            if r.get("think_closed") is False or r.get("reasoning_tokens") is None: nos+=1
    if not tot: return None
    return nos/tot
def k10_status(M,base,stored_rows=None):
    """(available, runav). runav False -> rdiv 'R n/a', R omitted (keyspec §2)."""
    # Spec §2: "R-UNAVAILABLE (pre-receipt): >1% NO-SPLIT among uncapped P2 pilot rows (P7)
    # or stored agreeing-cell median R < 30 → C-only". Neither clause fires on the observed
    # data (pilot 0% nosplit; stored medians qwen/20b/olmo ≫30), so R stays available.
    rs=[]
    for r in (stored_rows or []):
        if not r.get("_cap"):
            rt=r.get("reasoning_tokens")
            if isinstance(rt,int): rs.append(max(1,rt))
    if rs and float(sorted(rs)[len(rs)//2])<MED: return False,False
    pf=pilot_nosplit_frac(base)
    if pf is not None and pf>0.01: return False,False
    return True,True
