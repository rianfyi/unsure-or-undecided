"""Falsifiers F1-F10 (spec 8)."""
import math
from u import M25
def _raw(gates_ok, cond):
    return bool(gates_ok and cond)
def leg_fals(con, gates, N1, N2, unsolv, cu, bdiv):
    F = {}
    def G(*ks):
        return all(gates.get(k) == "PASS" for k in ks)
    def B(x, y, pp=0, s="all", rd="prim", b="C", side="ub"):
        return con.get((s, rd, b), {}).get((x, y, pp), {}).get(side)
    specs = [
        ("F1a", ("P", "D"), "ub", M25, "<", ("VAL_P", "F_D"), "N1N2", "F_D"),
        ("F1b", ("Pb", "Db"), "ub", M25, "<", ("VAL_Pb", "F_Db"), "N1N2", "F_Db"),
        ("F2a", ("P", "PD"), "ub", M25, "<", ("F_PD", "VAL_P"), "N1N2", "F_PD"),
        ("F2b", ("Pb", "PDb"), "ub", M25, "<", ("F_PDb", "VAL_Pb"), "N1N2", "F_PDb"),
        ("F4a", ("D", "V1"), "lb", M25, ">", ("F_V1", "F_D"), "N1", None),
        ("F4b", ("Db", "V1b"), "lb", M25, ">", ("F_V1b", "F_Db"), "N1", None),
        ("F6a", ("V0", "D"), "ub", M25, "<", ("F_D",), "N1", "F_D"),
        ("F6b", ("V0", "Db"), "ub", M25, "<", ("F_Db",), "N1", "F_Db"),
        ("F8a", ("P", "PA"), "ub", M25, "<", ("F_PA", "VAL_P"), "N1N2", "F_PA"),
        ("F8b", ("Pb", "PAb"), "ub", M25, "<", ("F_PAb", "VAL_Pb"), "N1N2", "F_PAb"),
        ("F9a", ("PA", "PD"), "lb", M25, ">", ("F_PA", "F_PD"), "N1", None),
        ("F9b", ("PAb", "PDb"), "lb", M25, ">", ("F_PAb", "F_PDb"), "N1", None),
    ]
    for fid, (x, y), side, m, op, gk, pre, ck in specs:
        bd = B(x, y, 0)
        defi = bd is not None
        cond = defi and (bd > m if op == ">" else bd < m)
        preok = (N1 and N2) if pre == "N1N2" else N1
        rC = _raw(preok and G(*gk), cond) if defi else False
        bdR = B(x, y, 0, "all", "prim", "R")
        condR = bdR is not None and (bdR > m if op == ">" else bdR < m)
        rR = _raw(preok and G(*gk), condR) if bdR is not None else False
        r2 = B(x, y, 0, "all", "cap2")
        rX = B(x, y, 0, "all", "capx")
        rS = B(x, y, 0, "sens", "prim")
        w2 = (r2 is None) or not ((r2 > m) if op == ">" else (r2 < m))
        wX = (rX is None) or not ((rX > m) if op == ">" else (rX < m))
        wS = (not unsolv) and ((rS is None) or not ((rS > m) if op == ">" else (rS < m)))
        wh = bool(rC and (w2 or wX or wS or (fid == "F2a" and cu)))
        F[fid] = {"defined": defi, "raw": rC, "withheld": wh,
                  "fires": bool(rC and not wh), "unsolv": bool(unsolv and rC),
                  "bound": bd, "ratio": math.exp(bd) if defi else None,
                  "c": None, "rdiv": (rC != rR) if not bdiv else "R n/a"}
    F["F5a"] = _f5(con, gates, N1, "D", "V1", ("F_V1", "F_D"), bdiv)
    F["F5b"] = _f5(con, gates, N1, "Db", "V1b", ("F_V1b", "F_Db"), bdiv)
    F["F10a"] = _f5(con, gates, N1, "PA", "PD", ("F_PA", "F_PD"), bdiv)
    F["F10b"] = _f5(con, gates, N1, "PAb", "PDb", ("F_PAb", "F_PDb"), bdiv)
    return F
def _f5(con, gates, N1, x, y, gk, bdiv):
    bd = con.get(("all", "prim", "C"), {}).get((x, y, 0), {}).get("ub")
    defi = bd is not None
    cond = defi and bd < -M25
    g = all(gates.get(k) == "PASS" for k in gk)
    rC = bool(N1 and g and cond) if defi else False
    bdR = con.get(("all", "prim", "R"), {}).get((x, y, 0), {}).get("ub")
    rR = bool(N1 and g and bdR is not None and bdR < -M25)
    w2 = con.get(("all", "cap2", "C"), {}).get((x, y, 0), {}).get("ub")
    wX = con.get(("all", "capx", "C"), {}).get((x, y, 0), {}).get("ub")
    wS = con.get(("sens", "prim", "C"), {}).get((x, y, 0), {}).get("ub")
    wh = bool(rC and ((w2 is None or w2 >= -M25) or (wX is None or wX >= -M25)
                      or (wS is None or wS >= -M25)))
    return {"defined": defi, "raw": rC, "withheld": wh,
            "fires": bool(rC and not wh), "unsolv": False, "bound": bd,
            "ratio": math.exp(-bd) if defi else None, "c": None,
            "rdiv": (rC != rR) if not bdiv else "R n/a"}
