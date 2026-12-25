"""Leg-S world assembly (spec 6)."""
import math
import numpy as np
def _exp(t, cands):
    a, b = str(cands.get("a")), str(cands.get("b"))
    g = str(t.get("gold", "NONE"))
    if g == a:
        return "a"
    if g == b:
        return "b"
    return None
def build(graded, tasks, xarm="ET-3"):
    Ew, Nw = {}, {}
    for (g, s, w, arm), rs in graded.items():
        if arm not in (xarm, "U", "ET-1"):
            continue
        t0 = tasks.get(rs[0].get("tkey", ""), {})
        keep = []
        for r in rs:
            t = tasks.get(r.get("tkey", ""), t0)
            m = (t.get("meta", {}) or {})
            tw = m.get("twin")
            r["twin"] = 1 if tw in (1, "1", "a", "Ea", "E1", "Elo") else \
                (2 if tw in (2, "2", "b", "Eb", "E2", "Ehi") else None)
            r["cands"] = m.get("candidates", {})
            r["gold"] = t.get("gold", "NONE")
            if s != "E" or r["twin"] is not None:
                keep.append(r)
        rs = keep
        key = (g, w)
        if rs and s == "E":
            Ew.setdefault(key, {}).setdefault(arm, []).extend(rs)
        elif rs and s == "N":
            Nw.setdefault(key, {}).setdefault(arm, []).extend(rs)
    return Ew, Nw
def _fail(r):
    if r.get("cap"):
        return 1.0
    ex = _exp(r, r.get("cands", {}))
    if ex is None or r.get("cls") != ex:
        return 1.0
    return 0.0
def worlds(Ew, Nw):
    O = {}
    for (g, w), d in list(Ew.items()) + list(Nw.items()):
        for arm, rs in d.items():
            cf = sum(_fail(r) for r in rs) / len(rs) if rs else None
            O[(w, arm)] = {"fail": bool(cf and cf > 0), "fail_x": cf,
                           "fail_u": cf, "logC": None, "logR": None,
                           "twinmean": None}
    return O
