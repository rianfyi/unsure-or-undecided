"""Leg-N rules N1-N4 (spec 3.5)."""
from u import M25, tcontrast
from ln import hyd, theta, _vs
def _c(con, dr):
    if dr == ">>":
        h = con["lb"] is not None and con["lb"] > M25
        r = con["ub"] is not None and con["ub"] < M25
    else:
        h = con["ub"] is not None and con["ub"] < M25
        r = con["lb"] is not None and con["lb"] > M25
    p = con["p"] if con["p"] is not None else 1.0
    hd = bool(con["p"] is not None and con["p"] < 0.025)
    return {"hold": h and hd, "rev": r, "p": p, "lb": con["lb"],
            "ub": con["ub"], "n": con["n"]}
def _rule(ok, consts, revs):
    if not ok:
        return ("UNTESTED", 1.0, False, False)
    p = max(c["p"] for c in consts)
    if all(c["hold"] for c in consts):
        return ("HOLDS", p, True, False)
    if revs is not None and all(c["rev"] for c in revs):
        return ("REVERSED", p, False, True)
    return ("INCONCLUSIVE", p, False, False)
def base(arts, shares, b):
    t = {x: theta(arts, x)[b] for x in
         ["V0", "D", "Db", "V1", "V1b", "P", "Pb", "PD", "PDb", "PA", "PAb"]}
    P = [("V0", "D", ">>", 0), ("V0", "Db", ">>", 0), ("D", "V1", "<<", 0),
         ("Db", "V1b", "<<", 0), ("D", "V1", "<<", 1), ("Db", "V1b", "<<", 1),
         ("P", "D", ">>", 0), ("Pb", "Db", ">>", 0), ("P", "PD", ">>", 0),
         ("Pb", "PDb", ">>", 0), ("P", "PA", ">>", 0), ("Pb", "PAb", ">>", 0)]
    d = {(x, y, pp): _c(hyd(arts, x, y, "<<" if dr == "<<" else ">>",
                            bool(pp))[b], dr) for x, y, dr, pp in P}
    g = {k: shares[k][b]["gate"] == "PASS" for k in shares}
    H = {}
    c1 = _c(t["V0"], ">>")
    H["N1"] = ("HOLDS" if c1["hold"] else ("REVERSED" if c1["rev"] else
               "INCONCLUSIVE"), c1["p"], c1["hold"], c1["rev"])
    H["N2"] = _rule(g["F_D"] and g["F_Db"], [d[("V0", "D", 0)],
                    d[("V0", "Db", 0)]], [d[("V0", "D", 0)], d[("V0", "Db", 0)]])
    n3c = [d[("D", "V1", 0)], d[("Db", "V1b", 0)], d[("D", "V1", 1)],
           d[("Db", "V1b", 1)]]
    r3, p3, h3, v3 = _rule(g["F_V1"] and g["F_D"] and g["F_V1b"] and
                           g["F_Db"], n3c, [d[("D", "V1", 0)],
                                             d[("Db", "V1b", 0)]])
    cs = d[("D", "V1", 0)]["hold"] and d[("Db", "V1b", 0)]["hold"] and not \
        (d[("D", "V1", 1)]["hold"] and d[("Db", "V1b", 1)]["hold"])
    if cs:
        r3, h3 = "INCONCLUSIVE", False
    H["N3"] = (r3, p3, h3, v3, cs)
    H["N4"] = _rule(g["VAL_P"] and g["VAL_Pb"] and g["F_D"] and g["F_Db"],
                    [d[("P", "D", 0)], d[("Pb", "Db", 0)]],
                    [d[("P", "D", 0)], d[("Pb", "Db", 0)]])
    return H, t, d, g
