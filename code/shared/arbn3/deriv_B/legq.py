"""B legQ: copy, frozen, ETcore, H6, commit."""
import json,os,hashlib,subprocess
def sha16(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()[:16]
def run_frozen(a_path,b_path,rows_g1,rows_g2,rows_g3,model,outdir):
    os.makedirs(outdir,exist_ok=True)
    fa=os.path.join(outdir,"frozenA.json");fb=os.path.join(outdir,"frozenB.json")
    ca=["python3","-B",a_path,"--rows",rows_g1,rows_g2,rows_g3,"--model",model,"--out",fa]
    cb=["python3","-B",b_path,"--rows",rows_g1,rows_g2,rows_g3,"--model",model]
    ra=subprocess.run(ca,capture_output=True,text=True)
    rb=subprocess.run(cb,capture_output=True,text=True)
    A=json.load(open(fa)) if os.path.exists(fa) else {}
    try: B=json.loads(rb.stdout) if rb.stdout.strip() else {}
    except Exception: B={}
    if isinstance(B,str): B=json.loads(B)
    return A,B,ra.stdout,rb.stdout
