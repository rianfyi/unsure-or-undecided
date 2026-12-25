"""B consts + import asserts (§0)."""
import hashlib
M25=0.28768207245178085
TAU=0.80
BASES=("C","R","A")
def cp(n): return 0.025**(1.0/n)
def sha16(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()[:16]
def sha_full(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def assert_prefix(path,prefix):
    h=sha_full(path)
    assert h.startswith(prefix),(path,h,prefix)
    return h
def check_imports(root):
    import os
    a=os.path.join(root,"analysis/arbn3/arbn_match_frozen.py")
    b=os.path.join(root,"analysis/arbq2/x3_normalize.py")
    c=os.path.join(root,"analysis/arbq/test/clean_hf1.py")
    d=os.path.join(root,"analysis/arbq/test/clean_hf2.py")
    e=os.path.join(root,"analysis/arbq/dev_readout/arbq_grade.py")
    f=os.path.join(root,"analysis/arbn3/pilot_exclusions.py")
    assert_prefix(a,"b8735393");assert_prefix(b,"83db3660")
    assert_prefix(c,"88c851c6");assert_prefix(d,"36f3fe02")
    assert_prefix(e,"a2c6f7cc");assert_prefix(f,"80762f2b")
LEG_N_ARMS=["V0","V1","V1b","D","Db","P","Pb","PD","PDb","PA","PAb"]
C23_ARMS=["D","P","PD"]
Q_ARMS=["CRQ1","CRQ2","PDQ1","DA1","DA2","P1"]
SETS=("all","sens","noarb")
RDS=("prim","cap2","capx")
