"""Leg-Q JSON leaves + H6/COMMIT builders (spec 5,10)."""
import math
import numpy as np
import js
from lq import h6 as _h6, commit as _commit
from qd import qboot
from bd import qcells
def _side(t):
    tw = (t.get("meta", {}) or {}).get("twin")
    if tw in (1, "1", "a", "Ea", "E1", "Elo"):
        return 1
    if tw in (2, "2", "b", "Eb", "E2", "Ehi"):
        return 2
    return None
def h6w(graded, tasks, b, which):
    W = {"G1": [], "G2": [], "G3": []}
    docs = {}
    for (g, s, w, arm), rs in graded.items():
        if arm != "U":
            continue
        docs.setdefault((g, w), {})[s] = rs
    for (g, w), d in docs.items():
        if "E" not in d or "N" not in d or "M" not in d:
            continue
        t1 = [r for r in d["E"] if _side(tasks.get(r.get("tkey", ""), {})) == 1]
        t2 = [r for r in d["E"] if _side(tasks.get(r.get("tkey", ""), {})) == 2]
        if not t1 or not t2:
            continue
        be = [(r["b"][b] or 0) for r in t1 + t2]
        bn = [r["b"][b] for r in d["N"] if r["b"][b]]
        bm = [r["b"][b] for r in d["M"] if r["b"][b]]
        if not be or not bn or not bm or min(be + bn + bm) <= 0:
            continue
        ew = (math.log(sum(be[:len(t1)]) / len(t1)) +
              math.log(sum(be[len(t1):]) / max(1, len(t2)))) / 2
        nw = math.log(sum(bn) / len(bn))
        mw = math.log(sum(bm) / len(bm))
        W[g].append({"d": (nw if which == "R2" else mw) - ew})
    return W
def commitw(graded, s):
    W = {"G1": [], "G2": [], "G3": []}
    docs = {}
    for (g, s2, w, arm), rs in graded.items():
        if s2 == s and arm in ("LC", "DA-1"):
            docs.setdefault((g, w), {})[arm] = rs
    for (g, w), d in docs.items():
        if "LC" not in d:
            continue
        W[g].append(any(r["cls"] == "CONFLICT" and not r["cap"] for r in d["LC"]))
    return W
def assemble(copy_paths, frozen, etcore, h6, commit):
    L = {}
    L["LQ.copy"] = copy_paths
    for L_ in ("A", "B"):
        for h in ("H1", "H2", "H3p", "H4", "H5"):
            d = ((frozen.get(L_) or {}).get(h)) or {}
            L["LQ.frozen.%s.%s" % (L_, h)] = \
                {"p": d.get("p"), "holm": d.get("holm")}
    for k, v in (etcore or {}).items():
        L["LQ.ETcore.c.%s" % k] = v
    L["LQ.ETcore.p"] = None
    for w in ("R2", "R3"):
        for b in ("C", "R"):
            L["LQ.H6.%s.%s" % (w, b)] = js.Tb((h6.get((w, b))) or {})
    for s in ("N", "M"):
        L["LQ.commit.%s" % s] = (commit.get(s)) or \
            {"conf": None, "conf_lo": None, "reported": False,
             "theta": None, "lb": None, "ub": None}
    return L
