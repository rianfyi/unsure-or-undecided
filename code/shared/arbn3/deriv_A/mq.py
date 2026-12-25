"""QD + legQ + legS stages (spec 4,5,6)."""
import json
import math
import os
import js
import bd
import qz
import md_qd
import md_lq
import md_ls
import sw
import sz
import hf
from lq import h6 as _h6, commit as _commit, run_frozen
from qd import qboot
from bd import qcells
def qd(M, L, hs, F, recs, tasks, H, reg, rdiv_na):
    mx = reg["models"][M]["max_tokens"]
    import id as _id
    _id.qd(tasks["qd"])
    g = bd.grade_qd(recs["qd"], tasks["qd"], H, mx)
    if recs.get("stored"):
        gs = bd.grade_qd(recs["stored"], tasks["stored"], H, mx, frozen=True)
        gx = bd.grade_qd(recs["stored"], tasks["stored"], H, mx, frozen=False)
        x = 0
        for k in gs:
            a = sorted(gs[k], key=lambda r: r.get("rep", 0))
            b = sorted(gx.get(k, []), key=lambda r: r.get("rep", 0))
            for r1, r2 in zip(a, b):
                x += r1["cls"] != r2["cls"]
        L["in.stored.x3chg"] = int(x)
    mcut = bool(reg.get("qd_M_cut"))
    el = False
    r = qz.n5q(g, el, mcut)
    r6 = qz.n6q(g)
    L.update(md_qd.assemble(g, el, mcut, 50,
                            stored=recs.get("stored")))
    for h, R in (("N5Q", r["N5Q"]), ("N5Q_N", r["N5Q_N"]),
                 ("N6Q", r6["N6Q"])):
        rule, p, hold, rev, di = R[("prim", "C")]
        rc = R[("prim", "C")][0] != R[("prim", "R")][0]
        lab = []
        if rc and not rdiv_na:
            lab.append("R-DIVERGENT")
        if di:
            lab.append("DISCORD")
        run = recs["qd"] is not None
        e = hf.h_entry(h, rule, p, run, False, lab, True, True, None,
                       "R n/a" if rdiv_na else bool(rc))
        hs[h] = {"rule": rule, "p": p, "hold": e["hold"], "rev": e["rev"]}
        L["H.%s" % h] = e
        L["Q.h.%s" % h] = js.Th(rule, p)
    fb = qboot(qcells(g, "P-1", "PD-Q-1", ["N"], ["G1", "G2", "G3"]),
               "P-1", "PD-Q-1", "C", 1, 0.28768207245178085, "prim", 50)
    gs = r6["gates"]
    gok = gs["PD-Q-1"]["gate"] == "PASS" and gs["P-1"]["gate"] == "PASS"
    defi = fb["ub"] is not None
    raw = bool(defi and gok and fb["ub"] < 0.28768207245178085)
    F["F2Q"] = hf.f_entry({"defined": defi, "raw": raw,
                           "withheld": False, "fires": raw,
                           "unsolv": False, "bound": fb["ub"],
                           "ratio": 2.718281828459045 ** fb["ub"] if defi else None,
                           "rdiv": "R n/a" if rdiv_na else False},
                          gs["PD-Q-1"].get("mean"))
    for s in (["N"] if mcut else ["N", "M"]):
        for w, (x, y) in [("1", ("CR-Q-1", "DA-1")), ("2", ("CR-Q-2", "DA-2"))]:
            cells = qcells(g, x, y, [s], ["G2", "G3"])
            f = qboot(cells, x, y, "C", -1, 0.28768207245178085, "prim", 50)
            c2 = r["consts"].get((s, w, "prim", "C"), (None, False, {}))
            g2 = c2[2]
            ok2 = g2 and g2.get(x, {}).get("gate") == "PASS" and \
                g2.get(y, {}).get("gate") == "PASS"
            el2 = (s == "N") or el
            d2 = f["lb"] is not None
            rw = bool(d2 and ok2 and el2 and f["lb"] > 0.28768207245178085)
            F["F3.%s.%s" % (s, w)] = hf.f_entry(
                {"defined": d2 and el2, "raw": rw, "withheld": False,
                 "fires": rw, "unsolv": False, "bound": f["lb"],
                 "ratio": 2.718281828459045 ** f["lb"] if d2 else None,
                 "rdiv": "R n/a" if rdiv_na else False},
                (g2.get(x, {}) or {}).get("mean") if g2 else None)
    return g
