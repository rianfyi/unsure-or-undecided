"""Per-model legN assembly: sets, readings, labels, H leaves."""
import math
from u import M25, tcontrast
from ln import per_article, hyd, theta, sh
from rl import base
from r2 import wards
SETS = ("all", "sens", "noarb")
RDS = ("prim", "cap2", "capx")
SHK = ["F_V1", "F_V1b", "F_D", "F_Db", "F_PD", "F_PDb", "F_PA", "F_PAb",
       "VAL_P", "VAL_Pb"]
def solv_of(aria):
    out = {}
    for aid, arms in aria.items():
        num = den = 0
        for e, want in (("agree_1", "a1"), ("agree_2", "a2")):
            for r in arms.get(("V0", e), []):
                den += 1
                if not r["capped"] and r["cls"] == want:
                    num += 1
        out[aid] = (num / den) if den else None
    return out
def build(aria, R):
    solv = solv_of(aria)
    sens = {a for a, s in solv.items() if s is not None and s >= 0.75}
    noarb = {a for a, arms in aria.items()
             if all("ARB_ELSEWHERE" not in r["flags"] and "ARB_VISIBLE" not in r["flags"]
                    for rs in arms.values() for r in rs)}
    S = {"all": set(aria), "sens": sens, "noarb": noarb}
    unsolv = len(sens) < 0.75 * 47
    arts, shares, the, con, acom = {}, {}, {}, {}, {}
    for s in SETS:
        for rd in RDS:
            sub = {a: aria[a] for a in S[s] if a in aria}
            al = [per_article(sub[a], R, rd) for a in sorted(sub)]
            arts[(s, rd)] = al
            shares[(s, rd)] = {k: sh(al, k) for k in SHK}
            the[(s, rd)] = {x: theta(al, x) for x in
                            ["V0", "D", "Db", "V1", "V1b"]}
            con[(s, rd)] = _con(al)
    for rd in RDS:
        for a in aria:
            acom[(a, rd)] = per_article(aria[a], R, rd)
    return {"arts": arts, "shares": shares, "the": the, "con": con,
            "solv": solv, "S": S, "unsolv": unsolv, "acom": acom}
def _con(al):
    o = {}
    for b in ("C", "R", "A"):
        for x, y, pp in [("V0", "D", 0), ("V0", "Db", 0), ("D", "V1", 0),
                         ("Db", "V1b", 0), ("D", "V1", 1), ("Db", "V1b", 1),
                         ("P", "D", 0), ("Pb", "Db", 0), ("P", "PD", 0),
                         ("Pb", "PDb", 0), ("P", "PA", 0), ("Pb", "PAb", 0),
                         ("PA", "PD", 0), ("PAb", "PDb", 0), ("PA", "PD", 1),
                         ("PAb", "PDb", 1)]:
            o[(x, y, pp, b)] = hyd(al, x, y, "<<" , bool(pp))[b] \
                if (x, y) in [("D", "V1"), ("Db", "V1b")] else \
                hyd(al, x, y, ">>", bool(pp))[b]
    return o
def rules(st):
    R = {}
    for s in SETS:
        for rd in RDS:
            for b in ("C", "R", "A"):
                H1, t, d, g = base(st["arts"][(s, rd)], st["shares"][(s, rd)], b)
                H2 = wards(st["arts"][(s, rd)], st["shares"][(s, rd)], b, d)
                H1.update(H2)
                R[(s, rd, b)] = (H1, g)
    return R
