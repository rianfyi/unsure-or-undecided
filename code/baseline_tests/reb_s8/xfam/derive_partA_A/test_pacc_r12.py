"""R1.2 focused test: P_ACC / P_STAR report the crossing direction.

Owner ruling notes/S563_PARTA_RULING_R1_2026-11-13.md, section R1.2:
acc(p) = (1-p)(1-e) + p*h; A wins where (1-p)a + p*b >= 0 with
a = e_B - e_A, b = h_A - h_B, p_x = a/(a-b).
Labels: "every p" | "never" | "p >= p_x" | "p <= p_x".
Run: python3 analysis/reb_s8/xfam/derive_partA_A/test_pacc_r12.py
(or pytest on the same file).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import derive_A as D  # noqa: E402


def test_ruling_check_sc4_vs_et3():
    # e_A=0.0067, e_B=0.075, h_A=0.180, h_B=0.943 -> p <= ~0.082
    v, lab = D.pacc_of(0.0067, 0.075, 0.180, 0.943)
    assert abs(v - 0.082) < 0.005, v
    assert lab.startswith("p <="), lab


def test_sc4_vs_u_every_p():
    v, lab = D.pacc_of(0.0067, 0.0067, 0.180, 0.0)
    assert v == 0.0 and lab == "every p", (v, lab)


def test_high_side_wins():
    # a<0, b>0 -> A wins at high unsettleable shares
    v, lab = D.pacc_of(0.075, 0.0067, 0.943, 0.0)
    assert abs(v - 0.0675) < 0.002, v
    assert lab.startswith("p >="), lab


def test_both_up_every_p():
    v, lab = D.pacc_of(0.0, 0.0067, 0.02, 0.0)
    assert v == 0.0 and lab == "every p", (v, lab)


def test_both_down_never():
    v, lab = D.pacc_of(0.05, 0.01, 0.10, 0.50)
    assert v is None and lab == "never", (v, lab)


def test_pstar_directions():
    v, lab = D.pstar_of(2931.0, 2156.0, 4043.0, 9278.0)  # ET3 vs U
    assert abs(v - 0.129) < 0.002 and lab.startswith("p >="), (v, lab)
    v, lab = D.pstar_of(100.0, 200.0, 300.0, 50.0)  # dE<0,dN<0
    assert lab.startswith("p <="), (v, lab)
    v, lab = D.pstar_of(200.0, 100.0, 300.0, 50.0)  # dE>0,dN<0
    assert v is None and lab == "never", (v, lab)


if __name__ == "__main__":
    test_ruling_check_sc4_vs_et3()
    test_sc4_vs_u_every_p()
    test_high_side_wins()
    test_both_up_every_p()
    test_both_down_never()
    test_pstar_directions()
    print("R1.2 P_ACC/P_STAR direction tests pass")
