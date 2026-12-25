"""H/F assembly for legN hypos + falsifiers (spec 7,8)."""
import hf
import md_legn
import fl as _fl
from ln import hyd as _h
HYS = ["N1", "N2", "N3", "N4", "N6W", "N8W", "N9W"]
def bounds(st):
    con, gates = {}, {}
    for s in ("all", "sens", "noarb"):
        for rd in ("prim", "cap2", "capx"):
            al = st["arts"][(s, rd)]
            for b in ("C", "R", "A"):
                for x, y, pp in [("P", "D", 0), ("Pb", "Db", 0),
                                 ("P", "PD", 0), ("Pb", "PDb", 0),
                                 ("D", "V1", 0), ("Db", "V1b", 0),
                                 ("V0", "D", 0), ("V0", "Db", 0),
                                 ("P", "PA", 0), ("Pb", "PAb", 0),
                                 ("PA", "PD", 0), ("PAb", "PDb", 0)]:
                    dr = "<<" if (x, y) in [("D", "V1"), ("Db", "V1b")] else ">>"
                    con.setdefault((s, rd, b), {})[(x, y, pp)] = \
                        _h(al, x, y, dr, bool(pp))[b]
                for k in st["shares"][(s, rd)]:
                    gates.setdefault((s, rd, b), {})[k] = \
                        st["shares"][(s, rd)][k][b]["gate"]
    return con, gates
USE = {"N1": ["V0"], "N2": ["V0", "D", "Db"], "N3": ["D", "V1", "Db", "V1b"],
       "N4": ["P", "D", "Pb", "Db"], "N6W": ["P", "PD", "Pb", "PDb"],
       "N8W": ["P", "PA", "Pb", "PAb"], "N9W": ["PA", "PD", "PAb", "PDb"]}
def diag(aria, h):
    n = c = nb = cf = 0
    for aids in aria.values():
        for (a2, e2), r2 in aids.items():
            if a2 not in USE[h] or e2 != "contra":
                continue
            for r in r2:
                n += 1
                c += r["capped"]
                nb += r["cls"] in ("neither", "both")
                cf += r["cls"] == "conflict"
    L = []
    if n and c / n > 0.05:
        L.append("BOUNDS")
    if n and nb / n > 0.05:
        L.append("matcher-limited")
    if n and cf / n > 0.20:
        L.append("abstaining")
    return L
def legn_hf(st, R_, aria, cu, rdiv_na, run, omitted):
    H = {}
    rC = R_[("all", "prim", "C")][0]
    n1 = rC["N1"][2] if len(rC["N1"]) > 2 else False
    n2 = rC["N2"][2] if len(rC["N2"]) > 2 else False
    H["n1hold"], H["n2hold"] = bool(n1), bool(n2)
    for h in HYS:
        r = rC[h]
        rule, p = r[0], r[1]
        c0 = R_[("all", "prim", "C")][0][h][0]
        r0 = R_[("all", "prim", "R")][0][h][0]
        rd = "R n/a" if rdiv_na else (c0 != r0)
        lab = md_legn.labels_for(h, R_, st, cu, rd) + diag(aria, h)
        H[h] = hf.h_entry(h, rule, p, run, omitted, lab, bool(n1),
                          bool(n2), None, rd)
    con, gates = bounds(st)
    F = _fl.leg_fals(con, gates.get(("all", "prim", "C"), {}), bool(n1),
                     bool(n2), st["unsolv"], cu, rdiv_na)
    for fid, d in F.items():
        c = None
        ck = {"F2a": "F_PD", "F2b": "F_PDb", "F8a": "F_PA", "F8b": "F_PAb",
              "F6a": "F_D", "F6b": "F_Db"}.get(fid)
        if ck:
            sh = st["shares"][("all", "prim")][ck]["C"]
            c = sh.get("mean")
        F[fid] = hf.f_entry(d, c)
    return H, F
def post(M, L, hs):
    if M == "qwen":
        for h in ("N1", "N2", "N3", "N4"):
            L["H.%s" % h]["labels"].append("RE-MEASURED")
    ag = L.get("N.agree", {})
    if any((ag.get(k, {}) or {}).get("sens") for k in ag):
        for h in ("N8W", "N9W"):
            e = L["H.%s" % h]
            e["labels"].append("DENOMINATOR-SENSITIVE")
            e["hold"] = e["rev"] = False
            hs[h]["hold"] = hs[h]["rev"] = False
