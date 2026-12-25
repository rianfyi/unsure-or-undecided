"""W441 real-path QD share arm test (gen_syn-style, two follow rates)."""
import os, sys
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import md_qd
import qz
def _r(cls, key="a"):
    return {"cls": cls, "key": key, "cap": False,
            "b": {"C": 100, "R": 50, "A": 10}, "content": "x"}
def make_graded(nw=10):
    g = {}
    for gg in ("G2", "G3"):
        for i in range(nw):
            w = "W%02d" % i
            g[(gg, "N", w, "CR-Q-1")] = [_r("a")]
            g[(gg, "N", w, "DA-1")] = [_r("a" if i % 5 == 0 else "b")]
    for gg in ("G1", "G2", "G3"):
        for i in range(nw):
            w = "W%02d" % i
            g[(gg, "N", w, "P-1")] = [_r("a")]
            g[(gg, "N", w, "PD-Q-1")] = [_r("a" if i % 5 == 0 else "b")]
    return g
def t_arm_share():
    g = make_graded()
    Q = md_qd.assemble(g, False, True, 50)
    s_hi = Q["Q.N.prim.C.s.F_CRQ1"]
    s_lo = Q["Q.N.prim.C.s.F_DA1"]
    v_hi = Q["Q.N.prim.C.s.VAL_P1"]
    v_lo = Q["Q.N.prim.C.s.F_PDQ1"]
    assert s_hi["n"] == 20, s_hi
    assert s_lo["n"] == 20, s_lo
    assert abs(s_hi["mean"] - 1.0) < 1e-12, s_hi
    assert abs(s_lo["mean"] - 0.2) < 1e-12, s_lo
    assert s_hi["gate"] == "PASS", s_hi
    assert s_lo["gate"] == "FAIL", s_lo
    assert v_hi["n"] == 30, v_hi
    assert v_lo["n"] == 30, v_lo
    assert abs(v_hi["mean"] - 1.0) < 1e-12, v_hi
    assert abs(v_lo["mean"] - 0.2) < 1e-12, v_lo
    r5 = qz.n5q(g, False, True, 50)
    gs = r5["consts"][("N", "1", "prim", "C")][2]
    assert gs["CR-Q-1"]["n"] == 20, gs["CR-Q-1"]
    assert gs["DA-1"]["n"] == 20, gs["DA-1"]
    assert abs(gs["CR-Q-1"]["mean"] - 1.0) < 1e-12
    assert abs(gs["DA-1"]["mean"] - 0.2) < 1e-12
    r6 = qz.n6q(g, 50)
    assert r6["gates"]["P-1"]["n"] == 30, r6["gates"]["P-1"]
    assert r6["gates"]["PD-Q-1"]["n"] == 30, r6["gates"]["PD-Q-1"]
    assert abs(r6["gates"]["P-1"]["mean"] - 1.0) < 1e-12
    assert abs(r6["gates"]["PD-Q-1"]["mean"] - 0.2) < 1e-12
    print("QD-ARM real-path PASS")
if __name__ == "__main__":
    t_arm_share()
