"""Q-D hypothesis assembly N5Q/N5Q_N/N6Q (spec 4.5)."""
from u import M25
from qd import qboot, qshare
from bd import qcells, qshare_cells
RDS = ("prim", "cap2", "capx")
def _cf(f, rev):
    hb = f["ub"] is not None and f["ub"] < M25 if not rev else \
        f["lb"] is not None and f["lb"] > M25
    hd = bool(f["p"] is not None and f["p"] < 0.025)
    rv = f["lb"] is not None and f["lb"] > M25 if not rev else \
        f["ub"] is not None and f["ub"] < M25
    return {"hold": bool(hb and hd), "hold_b": bool(hb), "rev": bool(rv),
            "p": f["p"] if f["p"] is not None else 1.0, "f": f,
            "discord": bool(hd != bool(hb))}
def n5q(graded, elig_M, m_cut, frame_n=50):
    strata = ["N"] + ([] if (m_cut or not elig_M) else ["M"])
    consts = {}
    for s in strata:
        for w, (x, y) in [("1", ("CR-Q-1", "DA-1")), ("2", ("CR-Q-2", "DA-2"))]:
            cells = qcells(graded, x, y, [s], ["G2", "G3"])
            gs = {a: qshare(qshare_cells(graded, a, [s], ["G2", "G3"], "F"),
                            a, frame_n) for a in (x, y)}
            for rd in RDS:
                for b in ("C", "R", "A"):
                    f = qboot(cells, x, y, b, -1, M25, rd, frame_n)
                    gok = gs[x]["gate"] == "PASS" and gs[y]["gate"] == "PASS"
                    el = True if s == "N" else elig_M
                    consts[(s, w, rd, b)] = (_cf(f, False), gok and el, gs)
    def rule(sub):
        R = {}
        for rd in RDS:
            for b in ("C", "R", "A"):
                cs = [consts[(s, w, rd, b)][0] for s, w in sub]
                ok = all(consts[(s, w, rd, b)][1] for s, w in sub)
                if not ok:
                    R[(rd, b)] = ("UNTESTED", 1.0, False, False, False)
                    continue
                p = max(c["p"] for c in cs)
                di = any(c["discord"] for c in cs)
                if all(c["hold"] for c in cs):
                    R[(rd, b)] = ("HOLDS", p, True, False, di)
                elif all(c["rev"] for c in cs):
                    R[(rd, b)] = ("REVERSED", p, False, True, di)
                else:
                    R[(rd, b)] = ("INCONCLUSIVE", p, False, False, di)
        return R
    use = [(s, w) for s in strata for w in ("1", "2")]
    useN = [("N", w) for w in ("1", "2")]
    return {"N5Q": rule(use), "N5Q_N": rule(useN), "consts": consts,
            "strata": strata}
def n6q(graded, frame_n=50):
    cells = qcells(graded, "P-1", "PD-Q-1", ["N"], ["G1", "G2", "G3"])
    gs = {"P-1": qshare(qshare_cells(graded, "P-1", ["N"], ["G1", "G2", "G3"],
                                     "V"), "P-1", frame_n),
          "PD-Q-1": qshare(qshare_cells(graded, "PD-Q-1", ["N"],
                                        ["G1", "G2", "G3"], "F"), "PD-Q-1",
                           frame_n)}
    R = {}
    for rd in RDS:
        for b in ("C", "R", "A"):
            f = qboot(cells, "P-1", "PD-Q-1", b, 1, M25, rd, frame_n)
            c = _cf(f, True)
            gok = gs["PD-Q-1"]["gate"] == "PASS" and gs["P-1"]["gate"] == "PASS"
            if not gok:
                R[(rd, b)] = ("UNTESTED", 1.0, False, False, False)
                continue
            if c["hold"]:
                R[(rd, b)] = ("HOLDS", c["p"], True, False, c["discord"])
            elif c["rev"]:
                R[(rd, b)] = ("REVERSED", c["p"], False, True, c["discord"])
            else:
                R[(rd, b)] = ("INCONCLUSIVE", c["p"], False, False, c["discord"])
    return {"N6Q": R, "cells": cells, "gates": gs}
