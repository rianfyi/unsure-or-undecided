"""Q-D + stored JSON leaves (spec 4,10)."""
import js
from qd import qboot, qshare
from bd import qcells, qshare_cells
QS = ["F_CRQ1", "F_CRQ2", "F_DA1", "F_DA2", "F_PDQ1", "VAL_P1"]
QMAP = {"F_CRQ1": "CR-Q-1", "F_CRQ2": "CR-Q-2", "F_DA1": "DA-1",
        "F_DA2": "DA-2", "F_PDQ1": "PD-Q-1", "VAL_P1": "P-1"}
def assemble(graded, elig_M, m_cut, frame_n=50, stored=None):
    Q = {}
    Q["Q.elig.M"] = {"rule": bool(elig_M), "cut": bool(m_cut), "final": True}
    strata = ["N"] + ([] if m_cut else ["M"])
    for s in strata:
        gens = ["G2", "G3"] if s == "M" else ["G1", "G2", "G3"]
        arms = ["CR-Q-1", "CR-Q-2", "DA-1", "DA-2"] if s == "M" else \
            ["CR-Q-1", "CR-Q-2", "DA-1", "DA-2", "P-1", "PD-Q-1"]
        for a in arms:
            cc = {}
            for (g, s2, w, a2), rs in graded.items():
                if s2 == s and a2 == a:
                    for r in rs:
                        cc[r["cls"]] = cc.get(r["cls"], 0) + 1
            Q["Q.%s.cls.%s" % (s, a)] = cc
            Q["Q.%s.capped.%s" % (s, a)] = sum(
                1 for (g, s2, w, a2), rs in graded.items() if s2 == s and
                a2 == a for r in rs if r["cap"])
        for rd in ("prim", "cap2", "capx"):
            for b in ("C", "R", "A"):
                for q, (x, y) in {"CRQ1-DA1": ("CR-Q-1", "DA-1"),
                                  "CRQ2-DA2": ("CR-Q-2", "DA-2"),
                                  "P1-PDQ1": ("P-1", "PD-Q-1")}.items():
                    if s == "M" and q == "P1-PDQ1":
                        continue
                    gs = ["G2", "G3"] if q != "P1-PDQ1" else ["G1", "G2", "G3"]
                    Q["Q.%s.%s.%s.d.%s" % (s, rd, b, q)] = js.Tb(
                        qboot(qcells(graded, x, y, [s], gs), x, y, b,
                              1 if q == "P1-PDQ1" else -1,
                              0.28768207245178085, rd, frame_n))
                for qq in (QS if s == "N" else
                           ["F_CRQ1", "F_CRQ2", "F_DA1", "F_DA2"]):
                    a = QMAP[qq]
                    gs = ["G2", "G3"] if s == "M" else ["G1", "G2", "G3"]
                    Q["Q.%s.%s.%s.s.%s" % (s, rd, b, qq)] = js.Tq(
                        qshare(qshare_cells(graded, a, [s], gs,
                                            "V" if qq == "VAL_P1" else "F"),
                               a, frame_n))
    from collections import Counter
    c = Counter()
    QA = ("CR-Q-1", "CR-Q-2", "PD-Q-1", "DA-1", "DA-2", "P-1")
    for (g, s2, w, a2), rs in graded.items():
        if a2 not in QA:
            continue
        for r in rs:
            if r["cls"] in ("BOTH", "OTHER"):
                c[(r["cls"], r.get("content", ""))] += 1
    Q["Q.nb"] = ["%d|%s|%s" % (c[k], k[0], k[1]) for k in
                 sorted(c, key=lambda k: (-c[k], k[0], k[1]))]
    Q["Q.pf10"] = {}
    for q in ("CRQ1-DA1", "CRQ2-DA2"):
        Q["Q.N.tokgap.%s" % q] = {"mean": None, "lo": None, "hi": None}
    Q["Q.N.desc.P1-CRQ1"] = {"theta": None, "lb": None, "ub": None}
    if stored is not None:
        for b in ("C", "R", "A"):
            Q["Q.drift.%s" % b] = {"theta": None, "G1": None, "G2": None,
                                   "G3": None, "n": 0, "miss": 0,
                                   "lo": None, "hi": None, "outside": False}
        for s in ("N", "M"):
            for a in ("DA1", "DA2", "P1"):
                Q["Q.%s.rep.%s" % (s, a)] = {"lr": None, "lo": None,
                                             "hi": None, "sh_run": None,
                                             "sh_stored": None}
            for q in ("CRQ1-DA1", "CRQ2-DA2", "P1-PDQ1"):
                Q["Q.%s.stref.%s" % (s, q)] = {"theta": None, "lb": None,
                                               "ub": None}
            for qq in ("F_DA1", "F_DA2", "VAL_P1"):
                Q["Q.%s.stgate.%s" % (s, qq)] = {"mean": None, "lo": None,
                                                 "hi": None, "gate": "NOT_COMPUTABLE"}
    return Q
