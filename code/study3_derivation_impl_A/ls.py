"""Leg S S1-S5 + CORE-R + calls + S6/curve (spec 6)."""
import math
import numpy as np
from scipy.stats import binom as _bin
from u import M25, boot, cp_ub, cp
def _genmeans(vg):
    return {g: float(np.mean(v)) for g, v in vg.items() if v}
def _boot_q(vg, stat, s, m, miss, deg_n=None):
    th = float(np.mean(list(_genmeans(vg).values()))) if vg else None
    n = sum(len(v) for v in vg.values())
    o = {"theta": th, "G1": None, "G2": None, "G3": None, "n": n,
         "miss": miss, "lb": None, "ub": None, "p": None, "hold": False,
         "hold_b": False, "discord": False, "deg": None}
    for g, m_ in _genmeans(vg).items():
        o[g] = m_
    if miss > 0 or not vg:
        return o
    bo, _ = boot(th, vg, s, m, 50)
    o.update({k: bo[k] for k in ("lb", "ub", "p", "deg")})
    o["hold"] = bool(o["p"] is not None and o["p"] < 0.025)
    return o
def s1(vg, miss):
    o = _boot_q(vg, None, -1, 0.05, miss)
    o["mean"] = o.pop("theta")
    gm = _genmeans(vg)
    if (o["deg"] and miss == 0) or (miss == 0 and o.get("lb") is None):
        flat = [x for v in vg.values() for x in v]
        b = sum(1 for x in flat if x > 0)
        n = 300
        ub = cp_ub(b, n)
        p = float(_bin.cdf(b, n, 0.05))
        o.update({"deg": True, "b": int(b), "ub_cp": float(ub), "p": p})
        o["hold"] = bool(p < 0.025)
        o["hold_b"] = bool(ub < 0.05)
    else:
        o["b"] = None
        o["ub_cp"] = None
        o["hold_b"] = bool(o["ub"] is not None and o["ub"] < 0.05)
        o["harm"] = bool(o["lb"] is not None and o["lb"] > 0.05)
    o["discord"] = bool(o["hold"] != o["hold_b"])
    return o
def s2s4(vg, miss, m, fail_lb):
    o = _boot_q(vg, None, -1, m, miss)
    o["hold_b"] = bool(o["ub"] is not None and o["ub"] < m)
    o["fail"] = bool(o["lb"] is not None and o["lb"] > fail_lb)
    o["discord"] = bool(o["hold"] != o["hold_b"])
    return o
def s3(vg, miss):
    gm = _genmeans(vg)
    th = float(np.mean(list(gm.values()))) if vg else None
    n = sum(len(v) for v in vg.values())
    o = {"mean": th, "G1": None, "G2": None, "G3": None, "n": n,
         "miss": miss, "lo": None, "hi": None, "p": None, "hold": False,
         "hold_b": False, "discord": False, "deg": None, "k": None,
         "cp_lo": None, "per_g": dict(gm)}
    for g, m_ in gm.items():
        o[g] = m_
    if not vg:
        return o
    bo, _ = boot(th, vg, 1, 0, 50, kind="q")
    o["lo"], o["hi"] = bo["lo"], bo["hi"]
    bc, _ = boot(th, vg, 1, 0.80, 50)
    o["p"] = bc["p"]
    o["hold"] = bool(o["p"] is not None and o["p"] < 0.025)
    flat = [x for v in vg.values() for x in v]
    deg = len(set(float(x) for x in flat)) == 1
    o["deg"] = bool(deg)
    if deg:
        k = sum(1 for x in flat if x == 1)
        o["k"] = int(k)
        o["cp_lo"] = float(cp(n))
    o["hold_b"] = bool(o["lo"] is not None and o["lo"] > 0.80)
    o["fail"] = bool(o["hi"] is not None and o["hi"] < 0.80)
    o["discord"] = bool(o["hold"] != o["hold_b"])
    return o
