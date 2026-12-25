"""B toys §11 exact."""
import math,sys,os
sys.path.insert(0,os.getcwd()+"/analysis/arbn3/deriv_B")
sys.path.insert(0,os.getcwd()+"/analysis/arbn3")
sys.path.insert(0,os.getcwd()+"/analysis/arbq2")
sys.path.insert(0,os.getcwd()+"/analysis/arbq/test")
sys.path.insert(0,os.getcwd()+"/analysis/arbq/dev_readout")
import numpy as np
from analysis.arbn3.deriv_B.stats import t_contrast,share_gate,boot_contrast,boot_share,t_p_at,tost_p
from analysis.arbn3.deriv_B.legs import binom_p,cp_ub
def ck(a,b,tol=1e-9):
    assert abs(a-b)<=tol,(a,b)
def legn_toy():
    import math
    mus={"101V0":(4000+6000)/2,"101D":(300+260)/2}
    # per spec compute LR etc via art_stats path
    from analysis.arbn3.deriv_B.legn_core import art_stats
    # build fake rows_by_cell
    def mk(vals): return [{"_C":v,"_R":v,"_A":v,"_cap":False,"_cls":"a1","_fol":True,"_val":True} for v in vals]
    # use direct means for toy check
    LRv0=[2.995732273554,1.609437912434,0.693147180560,2.995732273554]
    LRd=[0.113328685307,0,0.286571578168,0.693147180560]
    D=[a-b for a,b in zip(LRv0,LRd)]
    ck(D[0],2.882403588247,1e-9);ck(D[1],1.609437912434,1e-9);ck(D[2],0.406575602392,1e-9);ck(D[3],2.302585092994,1e-9)
    r=t_contrast(D,direc="gt")
    ck(r["mean"],1.800250549017,1e-9);ck(r["sd"],1.064915413467,1e-9);ck(r["se"],0.532457706733,1e-9)
    ck(r["q"],3.182446305284,1e-9);ck(r["lb"],0.105732487503,1e-9);ck(r["ub"],3.494768610530,1e-9);ck(r["p"],0.0328035806765,1e-9)
    assert not (r["lb"]>0.28768207245178085) and not (r["ub"]<0.28768207245178085)
    s=share_gate([1,1,0.5,1]);ck(s["mean"],0.875,1e-9);ck(s["sd"],0.25,1e-9);ck(s["lo"],0.477194211839,1e-9);ck(s["hi"],1.272805788161,1e-9)
    assert s["gate"]=="UNRESOLVED"
    s2=share_gate([1,1,1,1]);assert s2["deg"] and s2["k"]==4;ck(s2["cp_lo"],0.397635364384,1e-9);assert s2["gate"]=="UNRESOLVED"
    print("legN toy OK")
def qd_toy():
    g2=[1,1,0,1,1,1,0,1];g3=[1,1,1,1,0,1,1,1]
    r=boot_share({"G2":g2,"G3":g3},{"G1":8,"G2":8,"G3":8})
    ck(r["mean"],0.8125,1e-12);ck(r["lo"],0.625,1e-12);ck(r["hi"],1.0,1e-12)
    assert r["_star"][0]==0.625 and r["_star"][1]==0.875
    print("qd gate OK",r["mean"],r["lo"],r["hi"])
    G2=[.40,-.20,.05,.30,.00,.25,.10,-.05];G3=[.20,.10,-.10,.35,.05,.15,-.25,.30]
    c=boot_contrast({"G2":G2,"G3":G3},{"G1":8,"G2":8,"G3":8},-1,0.28768207245178085)
    ck(c["theta"],0.103125,1e-12);ck(c["lb"],0.015625,1e-9);ck(c["ub"],0.196875,1e-9);ck(c["p"],1/10001,1e-12)
    ck(c["_star"][0],0.103125,1e-12);ck(c["_star"][1],0.040625,1e-12)
    assert c["hold"] and c["lb"] is not None
    print("qd contrast OK")
def s1_toy():
    per={"G1":[0,1],"G2":[0,0],"G3":[-1,0]}
    r=boot_contrast(per,{"G1":2,"G2":2,"G3":2},-1,0.05)
    ck(r["theta"],0.0,1e-12);ck(r["lb"],-0.333333333333,1e-9);ck(r["ub"],0.333333333333,1e-9);ck(r["p"],0.3084691530847,1e-9)
    ck(r["_star"][0],-0.166666666667,1e-9);ck(r["_star"][1],0.333333333333,1e-9);ck(r["_star"][2],0.166666666667,1e-9)
    ck(cp_ub(2,300),0.023873,1e-5);ck(binom_p(2,300,0.05),0.000029,1e-5)
    ck(cp_ub(8,300),0.051866,1e-5);ck(binom_p(8,300,0.05),0.034066,1e-5)
    ck(cp_ub(7,300),0.047483,1e-5);ck(binom_p(7,300,0.05),0.015968,1e-5)
    print("s1 toy OK")
def tost_toy():
    import math
    from scipy import stats as st
    M=0.28768207245178085
    eq=[0.02,-0.01,0.03,0.00,0.015,-0.02,0.01,0.005,-0.008,0.012]
    p=tost_p(eq)
    n=len(eq);mean=float(__import__("numpy").mean(eq));sd=float(__import__("numpy").std(eq,ddof=1));se=sd/math.sqrt(n)
    e_lo=float(st.t.cdf((mean-M)/se,n-1));e_hi=float(st.t.sf((mean+M)/se,n-1))
    ck(p,max(e_lo,e_hi),1e-12)
    assert p<0.025,(p,)
    hi=[0.55,0.48,0.62,0.51,0.58,0.45,0.60,0.52,0.57,0.49]
    p2=tost_p(hi)
    assert p2>0.975,(p2,)
    lo=[-0.55,-0.48,-0.62,-0.51,-0.58,-0.45,-0.60,-0.52,-0.57,-0.49]
    p3=tost_p(lo)
    assert p3>0.975,(p3,)
    assert tost_p([0.1,0.2]) is None
    assert tost_p([0.1]*5) is None
    assert t_p_at([0.5,0.4,0.6,0.55,0.45,0.52,0.48,0.58,0.42,0.51],direc="gt") is not None
    r=t_contrast(eq,direc="lt")
    ck(r["p"],e_lo,1e-12)
    print("tost toy OK",round(p,6),round(p2,6),round(p3,6))
def n9w_toy():
    from analysis.arbn3.deriv_B.eng_legn import n9w,i1
    from analysis.arbn3.deriv_B.stats import t_contrast
    eq=[0.02,-0.01,0.03,0.00,0.015,-0.02,0.01,0.005,-0.008,0.012]
    hi=[0.55,0.48,0.62,0.51,0.58,0.45,0.60,0.52,0.57,0.49]
    def mk(vs,di="gt"):
        r=t_contrast(vs,direc=di);r["_vs"]=list(vs);return r
    SH=lambda k:{"gate":"PASS"}
    e=[mk(eq),mk(eq)];pe=[mk(eq),mk(eq)]
    (rl,p),cs=n9w(e,pe,SH)
    assert rl=="HOLDS" and p<0.025,(rl,p)
    e2=[mk(hi),mk(eq)];pe2=[mk(eq),mk(eq)]
    (rl2,p2),_=n9w(e2,pe2,SH)
    assert rl2=="INCONCLUSIVE" and p2>0.9,(rl2,p2)
    (a,b)=i1(mk(eq,"lt"),mk(eq,"lt"),SH)
    assert a[0]=="EQUIVALENT" and b[0]=="EQUIVALENT",(a,b)
    (a2,b2)=i1(mk(hi,"lt"),mk(eq,"lt"),SH)
    assert a2[0]=="DIRECTIVE-COSTLIER",(a2,)
    print("n9w/i1 toy OK",rl,round(p,6),rl2,a[0])
def frozen_parse_toy():
    from analysis.arbn3.deriv_B.legq_run import frozen_leaves,etcore_of
    D={"hypotheses":{"H1":{"p_max":0.001,"holm_reject":True},"H2":{"p_max":0.4,"holm_reject":False},"H3'":{"p_max":0.01,"holm_reject":True},"H4":{"p_max":0.002,"holm_reject":True},"H5":{"p_max":0.9,"holm_reject":False}},"constituents":[{"hyp":"H1","stratum":"N","arm":"ET-1","p":0.001},{"hyp":"H1","stratum":"M","arm":"ET-1","p":0.002},{"hyp":"H1","stratum":"N","arm":"ET-2","p":0.003},{"hyp":"H1","stratum":"M","arm":"ET-2","p":0.004},{"hyp":"H3'","stratum":"E","arm":"ET-1","p":0.01},{"hyp":"H3'","stratum":"E","arm":"ET-2","p":0.02},{"hyp":"H4","stratum":"N","arm":"ET-1","p":0.002},{"hyp":"H4","stratum":"N","arm":"ET-2","p":0.03}]}
    fl=frozen_leaves(D)
    assert fl["H3p"]["p"]==0.01 and fl["H3p"]["holm"]==True
    ps,p,rule=etcore_of(D)
    assert ps["H1.N.ET-1"]==0.001 and abs(p-0.03)<1e-12 and rule=="NOT_HELD",(p,rule)
    print("frozen parse toy OK")
def edge_toy():
    s0=share_gate([]);assert s0["n"]==0 and s0["mean"] is None and s0["deg"] is False and s0["gate"]=="NOT_COMPUTABLE"
    s1=share_gate([0.7]);assert s1["n"]==1 and s1["sd"] is None and s1["deg"] is False and s1["gate"]=="NOT_COMPUTABLE"
    s2=share_gate([0.4,0.4]);assert s2["deg"] is False and s2["lo"] is None and s2["gate"]=="NOT_COMPUTABLE"
    from analysis.arbn3.deriv_B.emit_legn3 import nspec_word
    r=nspec_word({},"all","D","V1",None);assert r=={"rule":"NOT_COMPUTABLE","p":None},r
    from analysis.arbn3.deriv_B.legn_core import art_stats
    rr=[{"_C":10,"_R":20,"_A":30,"_cap":False,"_cls":"x","_ct":"","_fol":True}]
    ag=[{"_C":8,"_R":8,"_A":8,"_cap":False,"_cls":"a1","_ct":"","_fol":True}]
    rows={("a","D","contra"):rr,("a","PA","contra"):rr,("a","D","agree_1"):ag,("a","D","agree_2"):ag,("a","PA","agree_1"):ag,("a","PA","agree_2"):ag}
    a=art_stats(rows,"a","D","C","prim",1)
    assert a["LRpp"] is not None and a["_ppLR"] is not None
    b=art_stats(rows,"a","PA","C","prim",1)
    assert b["LR"] is not None and b["LRpp"] is None and b["_ppLR"] is not None
    print("edge toy OK")
def closure_toy():
    """W453-1: Mk/Ms bind their own (set,reading,basis) cell (spec §3.2/§3.3)."""
    from analysis.arbn3.deriv_B.runA import build_legn
    prows=[]
    for aid,flags in (("1",[]),("2",[]),("3",["ARB_VISIBLE"])):
        for arm in ("V0","D"):
            for e in ("contra","agree_1","agree_2"):
                for _ in range(3):
                    cls="a1" if e=="agree_1" else ("a2" if e=="agree_2" else "x")
                    prows.append({"_aid":aid,"_arm":arm,"_edit":e,
                        "_task":{"meta":{"target_k":1,"flags":flags}},
                        "_C":100.0,"_R":100.0,"_A":100.0,"_cap":False,
                        "_cls":cls,"_fol":True,"_val":True})
    Lg=build_legn(prows,4)
    n_all,_=Lg["R"][("all","prim","C")]["Mk"]("V0","D","gt")
    n_noa,_=Lg["R"][("noarb","prim","C")]["Mk"]("V0","D","gt")
    assert (n_all["n"],n_noa["n"])==(3,2),(n_all["n"],n_noa["n"])
    g_all=Lg["R"][("all","prim","C")]["Ms"]("D")
    g_noa=Lg["R"][("noarb","prim","C")]["Ms"]("D")
    assert (g_all["n"],g_noa["n"])==(3,2),(g_all["n"],g_noa["n"])
    print("closure toy OK")
def qd_sign_toy():
    """W453-2: N5-Q s=-1, N6-Q s=+1, m=+m25 (spec §4.2). Same diffs, opposite p."""
    from analysis.arbn3.deriv_B.qd_full import contrast
    tasks={};rows=[]
    for w in ("w1","w2"):
        for arm in ("CR-Q-1","DA-1","P-1","PD-Q-1"):
            key="k_%s_%s"%(arm,w)
            tasks[key]={"meta":{"generator":"G2","stratum":"N","arm":arm},"doc":w}
            cost=100.0 if arm in ("CR-Q-1","P-1") else 10.0
            rows.append({"_gen":"G2","_s":"N","_arm":arm,"_w":w,"_cls":"a","_ct":"Ax",
                "_cap":False,"_F":True,"_C":cost,"_R":cost,"_A":cost})
    c1=contrast(tasks,rows,"CR-Q-1","DA-1","N","C","prim",["G2"])
    c2=contrast(tasks,rows,"P-1","PD-Q-1","N","C","prim",["G2"])
    assert abs(c1["theta"]-c2["theta"])<1e-12 and c1["theta"]>0.2876
    assert c1["p"]>0.9 and c2["p"]<0.1,(c1["p"],c2["p"])
    print("qd sign toy OK",round(c1["p"],4),round(c2["p"],4))
def legs_stratum_toy():
    """W453-3: S2/S3 read N rows, S4 E twin-means when docs collide (spec §6)."""
    from analysis.arbn3.deriv_B.legs_cost import s2_worlds,s3_eval,s4_worlds
    rows=[]
    for w in ("d1","d2"):
        for t,c in ((1,800.0),(2,800.0)):
            rows.append({"_gen":"G1","_w":w,"_s":"E","_arm":"ET-3","_twin":t,"rep":0,
                "_C":c,"_R":c,"_A":c,"_cap":False,"_cls":"a"})
        for t,c in ((1,550.0),(2,550.0)):
            rows.append({"_gen":"G1","_w":w,"_s":"E","_arm":"U","_twin":t,"rep":0,
                "_C":c,"_R":c,"_A":c,"_cap":False,"_cls":"a"})
        rows.append({"_gen":"G1","_w":w,"_s":"N","_arm":"ET-3","_twin":None,"rep":0,
            "_C":100.0,"_R":100.0,"_A":100.0,"_cap":False,"_cls":"CONFLICT"})
        rows.append({"_gen":"G1","_w":w,"_s":"N","_arm":"U","_twin":None,"rep":0,
            "_C":20000.0,"_R":20000.0,"_A":20000.0,"_cap":False,"_cls":"a"})
    p2,m2=s2_worlds(rows,("G1",),"ET-3","C","prim",1)
    assert m2==0 and abs(p2["G1"][0]-(math.log(100.0)-math.log(20000.0)))<1e-9,(p2,)
    s3=s3_eval(rows,("G1",),"ET-3",1)
    assert s3["mean"]==1.0 and s3["k"]==2,(s3,)
    p4,m4=s4_worlds(rows,("G1",),"ET-3","C","prim",1)
    assert m4==0 and abs(p4["G1"][0]-(math.log(800.0)-math.log(550.0)))<1e-9,(p4,)
    print("legs stratum toy OK")
def h6_pair_toy():
    """W453-4: H6 pairs per-world e_w/n_w/m_w; unpaired worlds excluded (spec §5)."""
    from analysis.arbn3.deriv_B.legq_h6 import h6_lists,h6_boot
    tasks={};rows=[]
    def T(key,gen,s,doc):
        tasks[key]={"meta":{"generator":gen,"stratum":s,"arm":"U"},"doc":doc}
    def R_(key,gen,w,s,twin,cost):
        rows.append({"_gen":gen,"_w":w,"_s":s,"_arm":"U","_twin":twin,"rep":0,
            "_C":cost,"_R":cost,"_A":cost,"_cap":False})
    for w,ec,nc,mc in (("a",100.0,1000.0,500.0),("b",200.0,2000.0,1000.0)):
        for t in (1,2):
            T("E_%s_%d"%(w,t),"G1","E",w);R_("E_%s_%d"%(w,t),"G1",w,"E",t,ec)
        T("N_"+w,"G1","N",w);R_("N_"+w,"G1",w,"N",None,nc)
        T("M_"+w,"G1","M",w);R_("M_"+w,"G1",w,"M",None,mc)
    T("Ec1","G1","E","c");R_("Ec1","G1","c","E",1,50.0);R_("Ec2","G1","c","E",2,50.0)
    T("Nd","G1","N","d");R_("Nd","G1","d","N",None,1000000.0)
    R2,R3,m2,m3=h6_lists(rows,tasks,("G1",),"C")
    assert (m2,m3)==(0,0),(m2,m3)
    assert len(R2["G1"])==2 and abs(sum(R2["G1"])/2-math.log(10.0))<1e-9,(R2,)
    assert len(R3["G1"])==2 and abs(sum(R3["G1"])/2-math.log(5.0))<1e-9,(R3,)
    r=h6_boot(R2)
    assert r["n"]==2 and abs(r["theta"]-math.log(10.0))<1e-12,(r,)
    print("h6 pair toy OK")
def k10_toy():
    """W453-3: R-availability follows the §2 condition (pilot nosplit, stored median R)."""
    from analysis.arbn3.deriv_B.k10 import k10_status
    big=[{"reasoning_tokens":1000,"_cap":False}]*10
    assert k10_status("qwen","/nonexistent",big)==(True,True)
    small=[{"reasoning_tokens":10,"_cap":False}]*10
    assert k10_status("qwen","/nonexistent",small)==(False,False)
    assert k10_status("gptoss120b","/nonexistent",None)==(True,True)
    print("k10 toy OK")
if __name__=="__main__":
    legn_toy();qd_toy();s1_toy();tost_toy();n9w_toy();frozen_parse_toy();edge_toy()
    closure_toy();qd_sign_toy();legs_stratum_toy();h6_pair_toy();k10_toy()
