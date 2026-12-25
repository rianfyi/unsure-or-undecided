"""B eng: per-model compute."""
import math,os,sys,json
import numpy as np
from analysis.arbn3.deriv_B.const import M25,TAU,LEG_N_ARMS
from analysis.arbn3.deriv_B.legn_core import art_stats,solv_of
from analysis.arbn3.deriv_B.model_legn import run_legn
from analysis.arbn3.deriv_B.eng_legn import hyps as legn_hyps
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
from analysis.arbn3.deriv_B.qd import gate_qd
def is_gptoss(m): return m in ("gptoss20b","gptoss120b")
def base_vals(rows,b,rd):
    vs=[]
    for r in rows:
        if rd=="capx" and r["_cap"]: continue
        v={"C":r["_C"],"R":r["_R"],"A":r["_A"]}[b]
        if rd=="cap2" and r["_cap"]: v=2*v
        vs.append(v)
    return vs
def qd_worlds(rows_qd,arm,s,gen,b,rd,key_fn):
    worlds={}
    for r in rows_qd:
        if r["_gen"]!=gen or r["_s"]!=s or r["_arm"]!=arm: continue
        if rd=="capx" and r["_cap"]: continue
        v={"C":r["_C"],"R":r["_R"],"A":r["_A"]}[b]
        if rd=="cap2" and r["_cap"]: v=2*v
        worlds[(gen,r["_w"])]=v
    return worlds
