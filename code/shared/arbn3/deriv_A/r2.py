"""Leg-N rules N6W/N8W/N9W/I1 (spec 3.5, secondary I1)."""
from u import M25, tcontrast
from ln import _vs
from rl import _rule
def wards(arts, shares, b, d):
    g = {k: shares[k][b]["gate"] == "PASS" for k in shares}
    H = {}
    H["N6W"] = _rule(g["F_PD"] and g["F_PDb"] and g["VAL_P"] and g["VAL_Pb"],
                     [d[("P", "PD", 0)], d[("Pb", "PDb", 0)]],
                     [d[("P", "PD", 0)], d[("Pb", "PDb", 0)]])
    H["N8W"] = _rule(g["F_PA"] and g["F_PAb"] and g["VAL_P"] and g["VAL_Pb"],
                     [d[("P", "PA", 0)], d[("Pb", "PAb", 0)]],
                     [d[("P", "PA", 0)], d[("Pb", "PAb", 0)]])
    H["N9W"] = n9(arts, shares, b)
    H["I1"] = i1(arts, shares, b)
    return H
def n9(arts, shares, b):
    outs = []
    for x, y in [("PA", "PD"), ("PAb", "PDb")]:
        for pp in (0, 1):
            vs = _vs(arts, x, y, b, bool(pp))
            outs.append((tcontrast(vs, M25, "<<"), tcontrast(vs, -M25, ">>")))
    ps = [(a["p"] if a["p"] is not None else 1.0) for a, _ in outs]
    ps += [(c["p"] if c["p"] is not None else 1.0) for _, c in outs]
    p = max(ps)
    g = all(shares[k][b]["gate"] == "PASS" for k in
            ("F_PA", "F_PAb", "F_PD", "F_PDb"))
    if not g:
        return ("UNTESTED", 1.0, False, False, False)
    ok = lambda i: outs[i][0]["ub"] is not None and outs[i][0]["ub"] < M25 \
        and outs[i][1]["lb"] is not None and outs[i][1]["lb"] > -M25
    if all(ok(i) for i in range(4)):
        return ("HOLDS", p, p < 0.025, False, False)
    rh = all(outs[i][0]["lb"] is not None and outs[i][0]["lb"] > M25
             for i in (0, 2))
    rl = all(outs[i][0]["ub"] is not None and outs[i][0]["ub"] < -M25
             for i in (0, 2))
    if rh or rl:
        return ("REVERSED", p, False, True, False)
    if ok(0) and ok(2) and not (ok(1) and ok(3)):
        return ("INCONCLUSIVE", p, False, False, True)
    return ("INCONCLUSIVE", p, False, False, False)
def i1(arts, shares, b):
    g = all(shares[k][b]["gate"] == "PASS" for k in
            ("F_V1", "F_D", "F_V1b", "F_Db"))
    if not g:
        return ("UNTESTED", 1.0)
    ds = [tcontrast(_vs(arts, x, y, b, False), M25, "<<") for x, y in
          [("D", "V1"), ("Db", "V1b")]]
    p = max(c["p"] if c["p"] is not None else 1.0 for c in ds)
    if all(c["lb"] is not None and c["lb"] > -M25 and c["ub"] is not None
           and c["ub"] < M25 for c in ds):
        return ("EQUIVALENT", p)
    if all(c["ub"] is not None and c["ub"] < M25 for c in ds):
        return ("NON-INFERIOR", p)
    return ("INCONCLUSIVE", p)
