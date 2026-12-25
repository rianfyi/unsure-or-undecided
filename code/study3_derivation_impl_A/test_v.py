"""Unit tests: QD + S1 toys (spec s11)."""
import os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from qd import qshare
from u import M25, cp_ub, boot
import ls
from scipy.stats import binom
def t_qd():
    g2 = [1, 1, 0, 1, 1, 1, 0, 1]
    g3 = [1, 1, 1, 1, 0, 1, 1, 1]
    cells = {"miss": 0, "G2": {"worlds": [{"a": {"ind": v}} for v in g2]},
             "G3": {"worlds": [{"a": {"ind": v}} for v in g3]}}
    o = qshare(cells, "a", 8)
    assert abs(o["mean"] - 0.8125) < 1e-12 and o["gate"] == "UNRESOLVED"
    assert abs(o["lo"] - 0.625) < 1e-12 and abs(o["hi"] - 1.0) < 1e-12
    v2 = [.40, -.20, .05, .30, .00, .25, .10, -.05]
    v3 = [.20, .10, -.10, .35, .05, .15, -.25, .30]
    bo, _ = boot(0.103125, {"G2": v2, "G3": v3}, -1, M25, 8)
    assert abs(bo["lb"] - 0.015625) < 1e-12
    assert abs(bo["ub"] - 0.196875) < 1e-12
    assert abs(bo["p"] - 1 / 10001) < 1e-12
    print("QD toy PASS")
def t_s1():
    o = ls.s1({"G1": [0.0, 1.0], "G2": [0.0, 0.0], "G3": [-1.0, 0.0]}, 0)
    assert abs(o["mean"]) < 1e-12
    assert abs(o["lb"] + 0.333333333333) < 1e-9
    assert abs(o["ub"] - 0.333333333333) < 1e-9
    assert abs(o["p"] - 0.3084691530847) < 1e-9 and not o["hold"]
    for b, ub, p in [(2, 0.023873, 0.000029), (8, 0.051866, 0.034066),
                     (7, 0.047483, 0.015968)]:
        assert abs(cp_ub(b, 300) - ub) < 1e-6
        assert abs(binom.cdf(b, 300, 0.05) - p) < 1e-6
    print("S1 toy PASS")
if __name__ == "__main__":
    t_qd()
    t_s1()
    print("UNIT-B PASS")
