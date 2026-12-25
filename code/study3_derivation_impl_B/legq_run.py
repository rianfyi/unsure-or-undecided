"""B frozen exec/parse + ET-core (keyspec §5 Q13)."""
import json,os,subprocess,sys
from analysis.arbn3.deriv_B.out import F
ETC=["H1.N.ET-1","H1.N.ET-2","H1.M.ET-1","H1.M.ET-2","H3p.E.ET-1","H3p.E.ET-2","H4.N.ET-1","H4.N.ET-2"]
def run_frozen(base,rows_g,model,outdir):
    """Run both frozen derivers unedited (keyspec §5 Q13)."""
    os.makedirs(outdir,exist_ok=True)
    fa=os.path.join(outdir,"frozenA.json");fb=os.path.join(outdir,"frozenB.json")
    a_path=os.path.join(base,"analysis/arbq/deriv_A/arbq_confirm.py")
    b_path=os.path.join(base,"analysis/arbq/deriv_B/arbq_confirm.py")
    ca=[sys.executable,"-B",a_path,"--rows"]+rows_g+["--model",model,"--out",fa]
    cb=[sys.executable,"-B",b_path,"--rows"]+rows_g+["--model",model]
    ra=subprocess.run(ca,capture_output=True,text=True,timeout=3600)
    rb=subprocess.run(cb,capture_output=True,text=True,timeout=3600)
    A=json.load(open(fa)) if os.path.exists(fa) else {}
    try: B=json.loads(rb.stdout) if rb.stdout.strip() else {}
    except Exception: B={}
    if isinstance(B,str): B=json.loads(B)
    return A,B,ra.stdout[-500:],rb.stderr[-500:]
def hyp_of(D,h):
    hy=(D.get("hypotheses") or {})
    if h in hy: return hy[h]
    if h=="H3p": return hy.get("H3'") or {}
    return {}
def frozen_leaves(D):
    o={}
    for h in ("H1","H2","H3p","H4","H5"):
        hh=hyp_of(D,h)
        o[h]={"p":F(hh.get("p_max")),"holm":hh.get("holm_reject")}
    return o
def const_p(D,hyp,st,arm):
    for c in (D.get("constituents") or []):
        hh=c.get("hyp")
        if hyp=="H3p" and hh=="H3'": hh="H3p"
        if hh==hyp and c.get("stratum")==st and c.get("arm")==arm:
            return c.get("p")
    return None
def etcore_of(D):
    """ET-core IUT from own-letter frozen run (keyspec §5 ET-CORE)."""
    ps={}
    for key in ETC:
        parts=key.split(".")
        if parts[0]=="H1": p=const_p(D,"H1",parts[1],parts[2])
        elif parts[0]=="H3p": p=const_p(D,"H3p","E",parts[2]) or const_p(D,"H3'","E",parts[2])
        else: p=const_p(D,"H4","N",parts[2])
        ps[key]=p
    vals=[p if p is not None else 1.0 for p in ps.values()]
    p=max(vals) if vals else 1.0
    rule="HOLDS" if p<0.025 else "NOT_HELD"
    return ps,p,rule
