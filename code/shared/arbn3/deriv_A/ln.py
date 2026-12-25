"""Leg N + c23 + P70 per-article stats (spec 3). C/R, A beside."""
import math
import numpy as np
from u import M25, tcontrast, share_gate
ARMS = ["V0", "V1", "V1b", "D", "Db", "P", "Pb", "PD", "PDb", "PA", "PAb"]
FARMS = ["V1", "V1b", "D", "Db", "PD", "PDb", "PA", "PAb"]
def amap(v, a1, a2, H):
    c = H[0].classify(v, a1, a2)
    assert c in ("a1", "a2"), "map STOP " + repr(v)
    return c
def per_article(aria, R, capmode="prim"):
    out = {}
    for x in ARMS:
        for b in ("C", "R", "A"):
            d = {"mu_c": None, "mu_a1": None, "mu_a2": None, "mu_g": None,
                 "LR": None, "F": None, "VAL": None, "LRpp": None}
            rc = [r for r in aria.get((x, "contra"), [])
                  if capmode != "capx" or not r["capped"]]
            r1 = [r for r in aria.get((x, "agree_1"), [])
                  if capmode != "capx" or not r["capped"]]
            r2 = [r for r in aria.get((x, "agree_2"), [])
                  if capmode != "capx" or not r["capped"]]
            th = 0.75 * R if capmode != "capx" else 1
            cc = [r["b"][b] * (2 if capmode == "cap2" and r["capped"] else 1)
                  for r in rc if r["b"][b] is not None]
            c1 = [r["b"][b] * (2 if capmode == "cap2" and r["capped"] else 1)
                  for r in r1 if r["b"][b] is not None]
            c2 = [r["b"][b] * (2 if capmode == "cap2" and r["capped"] else 1)
                  for r in r2 if r["b"][b] is not None]
            ok = [len(cc) >= th, len(c1) >= th, len(c2) >= th]
            if ok[0]:
                d["mu_c"] = float(np.mean(cc))
            if ok[1]:
                d["mu_a1"] = float(np.mean(c1))
            if ok[2]:
                d["mu_a2"] = float(np.mean(c2))
            if ok[1] and ok[2]:
                d["mu_g"] = (d["mu_a1"] + d["mu_a2"]) / 2
            if all(ok) and d["mu_g"] > 0:
                d["LR"] = math.log(d["mu_c"] / d["mu_g"])
            if x in FARMS and ok[0]:
                d["F"] = float(np.mean([1.0 if r["fol"] else 0.0 for r in rc]))
            if x in ("P", "Pb") and ok[0]:
                d["VAL"] = float(np.mean([1.0 if r["val"] else 0.0 for r in rc]))
            if x in ("D", "V1", "Db", "V1b") and d["LR"] is not None:
                f1 = [r["b"][b] * (2 if capmode == "cap2" and r["capped"] else 1)
                      for r in rc if r["fol"] and r["b"][b]]
                if f1 and d["mu_g"] > 0:
                    d["LRpp"] = math.log(float(np.mean(f1)) / d["mu_g"])
            out[(x, b)] = d
    return out
def _vs(arts, x, y, b, pp):
    k = "LRpp" if pp else "LR"
    vs = []
    for a in arts:
        dx, dy = a[(x, b)][k], a[(y, b)][k]
        if dx is not None and dy is not None and math.isfinite(dx) and math.isfinite(dy):
            vs.append(dx - dy)
    return vs
def hyd(arts, x, y, direction, pp=False):
    out = {}
    for b in ("C", "R", "A"):
        r = tcontrast(_vs(arts, x, y, b, pp), M25, direction)
        r["npp_out"] = 0
        out[b] = r
    if pp:
        j = len(_vs(arts, x, y, "C", False))
        out["C"]["npp_out"] = j - out["C"]["n"]
        out["R"]["npp_out"] = len(_vs(arts, x, y, "R", False)) - out["R"]["n"]
    return out
def theta(arts, x):
    return {b: tcontrast([a[(x, b)]["LR"] for a in arts
                          if a[(x, b)]["LR"] is not None and math.isfinite(a[(x, b)]["LR"])],
                         M25, ">>") for b in ("C", "R", "A")}
def sh(arts, key):
    x = key[2:] if key.startswith("F_") else key[4:]
    fld = "F" if key.startswith("F_") else "VAL"
    return {b: share_gate([a[(x, b)][fld] for a in arts
                           if a[(x, b)][fld] is not None]) for b in ("C", "R", "A")}
