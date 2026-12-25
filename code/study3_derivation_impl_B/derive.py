#!/usr/bin/env python3 -B
"""B CLI."""
import argparse,json,os,sys,hashlib,importlib.util as U
def sh(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--registry",required=True);ap.add_argument("--runs",required=True);ap.add_argument("--out",required=True)
    a=ap.parse_args()
    import numpy,scipy.stats
    from pathlib import Path as P
    base=str(P(__file__).resolve().parents[3])
    sys.path.insert(0,base)
    sys.path.insert(0,os.path.join(base,"analysis/arbn3/deriv_B"))
    for p,x in [("analysis/arbn3/arbn_match_frozen.py","b8735393"),("analysis/arbq2/x3_normalize.py","83db3660"),("analysis/arbq/test/clean_hf1.py","88c851c6"),("analysis/arbq/test/clean_hf2.py","36f3fe02"),("analysis/arbq/dev_readout/arbq_grade.py","a2c6f7cc"),("analysis/arbn3/pilot_exclusions.py","80762f2b")]:
        assert sh(os.path.join(base,p)).startswith(x),p
    from analysis.arbn3.deriv_B.wmodel import run_model
    from analysis.arbn3.deriv_B.mod_io import load_registry,load_runs
    reg=load_registry(a.registry);runs=load_runs(a.runs)
    os.makedirs(a.out,exist_ok=True)
    outs={}
    for M in reg["models"]: outs[M]=run_model(base,reg,runs,M,a.out)
    from analysis.arbn3.deriv_B.wpanel import run_panel
    run_panel(base,reg,runs,outs,a.out)
    print("wrote",a.out)
if __name__=="__main__": main()
