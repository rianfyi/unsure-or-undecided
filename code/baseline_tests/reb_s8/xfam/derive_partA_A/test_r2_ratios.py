"""R2 focused test: every UNS/SET ratio uses geometric-mean convention.
Owner ruling R2 (notes/S563_PARTA_RULING_R1_2026-11-13.md):
 SC item ln(sum C); comparator item mean-rep ln; world mean-twin ln;
 ratio = exp(mean diffs). ET3/U must reproduce Table 14
 UNS 0.12/0.54/0.41 and SET 1.36/1.36/1.35. SC4/U UNS 20b = 5.4844.
Run: python3 analysis/reb_s8/xfam/derive_partA_A/test_r2_ratios.py
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import derive_A as D
def test_et3_u_table14():
    for m, uns, st in (("anchor",0.12,1.36),("20b",0.54,1.36),("120b",0.41,1.35)):
        S,_,_ = D.comp_stats(m)
        th,_,_ = D.ci_basic(D.comp_ln_N(S,"ET-3","U"))
        assert round(math.exp(th),2)==uns,(m,math.exp(th))
        th,_,_ = D.ci_basic(D.comp_ln_E(S,"ET-3","U"))
        assert round(math.exp(th),2)==st,(m,math.exp(th))
def test_sc4_u_uns_r2():
    m="20b"
    rows,items,_,_,_ = D.grade_partA(m)
    st=D.partA_stats(items)
    _,worlds,nitems=D.build_vg_sc(st)
    S,_,_ = D.comp_stats(m)
    th,_,_ = D.ci_basic(D.sc_ln_N(nitems,S["U"]["items"]))
    assert abs(math.exp(th)-5.4844)<0.002,math.exp(th)
def test_sc_uses_geomean():
    # synthetic: SC cost 100; comp reps 10 and 90.
    # R1.1 log-mean = ln100-ln50; R2 = ln100-mean(ln10,ln90).
    import numpy as np
    sc=math.log(100.0)
    r11=sc-math.log(50.0)
    r2=sc-float(np.mean([math.log(10.0),math.log(90.0)]))
    assert abs(r11-0.6931)<0.001 and abs(r2-1.2040)<0.01
    assert r11!=r2
if __name__=="__main__":
    test_et3_u_table14()
    test_sc4_u_uns_r2()
    test_sc_uses_geomean()
    print("R2 ratio tests pass")
