"""LegN/C23/P70 JSON leaves + H/F (spec 7,8,10)."""
import math
import js
import mx
from ln import theta as _t, hyd as _h
ARMS = ["V0", "V1", "V1b", "D", "Db", "P", "Pb", "PD", "PDb", "PA", "PAb"]
DLS = [("V0-D", "V0", "D", 0), ("V0-Db", "V0", "Db", 0), ("D-V1", "D", "V1", 0),
       ("Db-V1b", "Db", "V1b", 0), ("ppD-V1", "D", "V1", 1),
       ("ppDb-V1b", "Db", "V1b", 1), ("P-D", "P", "D", 0),
       ("Pb-Db", "Pb", "Db", 0), ("P-PD", "P", "PD", 0),
       ("Pb-PDb", "Pb", "PDb", 0), ("P-PA", "P", "PA", 0),
       ("Pb-PAb", "Pb", "PAb", 0), ("PA-PD", "PA", "PD", 0),
       ("PAb-PDb", "PAb", "PDb", 0)]
def _dls(st, s, rd, b):
    o = {}
    al = st["arts"][(s, rd)]
    for code, x, y, pp in DLS:
        dr = "<<" if (x, y) in [("D", "V1"), ("Db", "V1b")] else ">>"
        r = _h(al, x, y, dr, bool(pp))[b]
        t = js.Tt(r)
        if pp:
            j = sum(1 for a in al if a[(x, "C")]["LR"] is not None and
                    a[(y, "C")]["LR"] is not None)
            t["npp_out"] = j - r["n"]
        else:
            t["npp_out"] = 0
        o[code] = t
    return o
def labels_for(h, R_, st, cu, rdiv):
    L = []
    ws = set(R_[(s, rd, b)][0][h][0] for s in ("all",) for rd in
             ("prim", "cap2", "capx") for b in ("C", "R"))
    if len(ws) > 1:
        L.append("CAP-SENSITIVE")
    if h in ("N1", "N2", "N3", "N4", "N6W", "N8W", "N9W"):
        w2 = set()
        for s in ("all", "sens"):
            r = R_[(s, "prim", "C")][0][h]
            w2.add(r[0])
        if len(w2) > 1:
            L.append("UNSTABLE")
    if st["unsolv"] and h in ("N1", "N2", "N3", "N4", "N6W"):
        L.append("UNSOLVABLE")
    if h in ("N3", "N9W"):
        r = R_[("all", "prim", "C")][0][h]
        if len(r) == 5 and r[4]:
            L.append("COMPLIANCE-SENSITIVE")
    if h == "N6W" and cu:
        L.append("COHORT-UNSTABLE")
    rc = R_[("all", "prim", "C")][0][h][0]
    rr = R_[("all", "prim", "R")][0][h][0]
    if rdiv == "R n/a":
        pass
    elif rc != rr:
        L.append("R-DIVERGENT")
    return sorted(L)
def assemble(st, R_, aria, R, run, omitted, cu, rdiv_na, remed):
    N = {}
    for arm in ARMS:
        for e in ("contra", "agree_1", "agree_2"):
            rs = [r for aids in aria.values() for (a2, e2), r2 in aids.items()
                  for r in r2 if a2 == arm and e2 == e]
            N["N.cell.%s.%s" % (arm, e)] = js.Tc(js.cell_counts(rs))
    for aid in aria:
        d0 = st["acom"][aid, "prim"]
        for arm in ARMS:
            for b in ("C", "R", "A"):
                d = d0.get((arm, b), {})
                for k in ("mu_c", "mu_a1", "mu_a2", "mu_g", "LR", "F",
                          "VAL", "LRpp"):
                    N["N.art.%s.%s.%s.%s" % (aid, arm, b, k)] = d.get(k)
    N["N.solv"] = dict(st["solv"])
    N["N.flagged"] = sorted({a for a in aria for rs in aria[a].values()
                             for r in rs if r["flags"]})
    N["N.unsolv"] = st["unsolv"]
    N["N.UNSOLVABLE"] = bool(st["unsolv"])
    N["N.incomplete"] = []
    N["N.n"] = {s: len(st["S"][s]) for s in ("all", "sens", "noarb")}
    for s in ("all", "sens", "noarb"):
        for rd in ("prim", "cap2", "capx"):
            for b in ("C", "R", "A"):
                H1 = R_[(s, rd, b)][0]
                th = {x: js.Tt(_t(st["arts"][(s, rd)], x)[b]) for x in ARMS}
                N["N.%s.%s.%s.theta" % (s, rd, b)] = th
                N["N.%s.%s.%s.d" % (s, rd, b)] = _dls(st, s, rd, b)
                N["N.%s.%s.%s.s" % (s, rd, b)] = \
                    {k: js.Ts(st["shares"][(s, rd)][k][b]) for k in st["shares"][(s, rd)]}
                N["N.%s.%s.%s.h" % (s, rd, b)] = \
                    {h: js.Th(H1[h][0], H1[h][1]) for h in H1 if h != "I1"}
    for s in ("all", "sens", "noarb"):
        N["N.%s.prim.nspec" % s] = mx.nspec(st, s)
    N["N.agree"] = mx.agrshift(st)
    N["N.desc"] = mx.desc(st)
    N["N.pf10"] = {"share": mx.pf10(aria)}
    N["N.nb"] = mx.nb(aria)
    return N
