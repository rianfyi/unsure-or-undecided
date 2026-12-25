"""N-SPEC + AGREE-SHIFT (spec 3.5)."""
import math
from u import M25, tcontrast
def nspec(st, s="all"):
    out = {}
    for w, (fv, fd, x, y) in {"a": ("F_V1", "F_D", "D", "V1"),
                              "b": ("F_V1b", "F_Db", "Db", "V1b")}.items():
        al = st["arts"][(s, "prim")]
        gv = st["shares"][(s, "prim")][fv]["C"]["gate"] == "PASS"
        gd = st["shares"][(s, "prim")][fd]["C"]["gate"] == "PASS"
        pairs = [(a[(fv[2:], "C")]["F"], a[(fd[2:], "C")]["F"]) for a in al]
        pairs = [(a, b_) for a, b_ in pairs if a is not None and b_ is not None]
        if not (gv and gd and len(pairs) >= 3):
            out[w] = {"rule": "UNTESTED", "p": 1.0}
            continue
        df = [a - b_ for a, b_ in pairs]
        ci = tcontrast(df, 0, ">>")
        sd0 = all(v == 0 for v in df)
        inside = (ci["lb"] is not None and ci["lb"] > -0.05 and ci["ub"] is not None
                  and ci["ub"] < 0.05) or (sd0 and abs(sum(df) / len(df)) < 0.05)
        if not inside:
            out[w] = {"rule": "UNTESTED", "p": 1.0}
            continue
        from ln import hyd as _h
        c = _h(al, x, y, "<<", False)["C"]
        if c["lb"] is None:
            out[w] = {"rule": "NOT_COMPUTABLE", "p": 1.0}
        elif c["lb"] > M25:
            out[w] = {"rule": "HOLDS", "p": c["p"]}
        elif c["ub"] is not None and c["ub"] < M25:
            out[w] = {"rule": "FALSIFIED", "p": c["p"]}
        else:
            out[w] = {"rule": "INCONCLUSIVE", "p": c["p"]}
    return out
def pf10(aria):
    return {x: float(sum(r["b"]["R"] / r["b"]["C"] for aids in aria.values()
                         for (a2, e2), r2 in aids.items() for r in r2
                         if a2 == x and e2 == "contra" and r["b"]["C"]) /
                  max(1, sum(1 for aids in aria.values()
                              for (a2, e2), r2 in aids.items() for r in r2
                              if a2 == x and e2 == "contra" and r["b"]["C"])))
            for x in ("V0", "V1", "V1b", "D", "Db", "P", "Pb", "PD", "PDb",
                      "PA", "PAb")}
def nb(aria):
    from collections import Counter
    c = Counter()
    for aids in aria.values():
        for r2 in aids.values():
            for r in r2:
                c[(r["cls"], r.get("content", ""))] += 1
    return ["%d|%s|%s" % (c[k], k[0], k[1]) for k in
            sorted(c, key=lambda k: (-c[k], k[0], k[1]))]
def desc(st):
    import math as _m
    al = st["arts"][("all", "prim")]
    ex, rm, tg, ib = {}, {}, {}, {}
    base = {}
    for x in ("V0", "V1", "V1b", "D", "Db", "P", "Pb", "PD", "PDb", "PA", "PAb"):
        vs = [a[(x, "C")]["mu_c"] - a[(x, "C")]["mu_g"] for a in al
              if a[(x, "C")]["mu_c"] is not None and a[(x, "C")]["mu_g"] is not None]
        ex[x] = float(sum(vs) / len(vs)) if vs else None
        base[x] = ex[x]
    for x in base:
        if x != "V0" and base[x] is not None and base["V0"]:
            rm[x] = 1 - base[x] / base["V0"]
        else:
            rm[x] = None
    return {"excess": ex, "removed": rm, "tokgap": tg, "infobox": ib}
def agrshift(st):
    out = {}
    for k, (x, ref) in {"PA-P": ("PA", "P"), "PAb-Pb": ("PAb", "Pb"),
                        "PA-PD": ("PA", "PD"), "PAb-PDb": ("PAb", "PDb")}.items():
        al = st["arts"][("all", "prim")]
        vs = []
        for a in al:
            mx, mr = a[(x, "C")]["mu_g"], a[(ref, "C")]["mu_g"]
            if mx and mr and mx > 0 and mr > 0:
                vs.append(math.log(mx / mr))
        ci = tcontrast(vs, 0, ">>")
        out[k] = {"mean": ci["mean"], "lb": ci["lb"], "ub": ci["ub"], "sens": None}
        flag = ci["lb"] is not None and (ci["lb"] > M25 / 2 or
                                         (ci["ub"] is not None and ci["ub"] < -M25 / 2))
        out[k]["sens"] = bool(flag)
    return out
