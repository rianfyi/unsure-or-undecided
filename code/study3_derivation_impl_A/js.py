"""JSON leaf templates + integrity (spec 10)."""
import math
def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x
def Tc(d):
    return {k: (d.get(k) if d.get(k) is not None else 0) for k in
            ("n", "capped", "a1", "a2", "both", "neither", "conflict", "none")}
def Tt(d):
    return {"mean": _f(d.get("mean")), "sd": _f(d.get("sd")), "n": d.get("n"),
            "lb": _f(d.get("lb")), "ub": _f(d.get("ub")), "p": _f(d.get("p"))}
def Ts(d):
    return {"mean": _f(d.get("mean")), "sd": _f(d.get("sd")), "n": d.get("n"),
            "lo": _f(d.get("lo", d.get("lb"))), "hi": _f(d.get("hi", d.get("ub"))),
            "deg": d.get("deg"), "k": d.get("k"), "cp_lo": _f(d.get("cp_lo")),
            "gate": d.get("gate")}
def Tb(d):
    return {"theta": _f(d.get("theta")), "G1": _f(d.get("G1")),
            "G2": _f(d.get("G2")), "G3": _f(d.get("G3")), "n": d.get("n"),
            "miss": d.get("miss"), "lb": _f(d.get("lb")), "ub": _f(d.get("ub")),
            "p": _f(d.get("p")), "hold": bool(d.get("hold")),
            "hold_b": bool(d.get("hold_b")), "discord": bool(d.get("discord")),
            "deg": d.get("deg")}
def Tq(d):
    return {"mean": _f(d.get("mean")), "G1": _f(d.get("G1")),
            "G2": _f(d.get("G2")), "G3": _f(d.get("G3")), "n": d.get("n"),
            "miss": d.get("miss"), "lo": _f(d.get("lo")), "hi": _f(d.get("hi")),
            "deg": d.get("deg"), "k": d.get("k"), "cp_lo": _f(d.get("cp_lo")),
            "gate": d.get("gate")}
def Th(rule, p):
    return {"rule": rule, "p": _f(p)}
def integ(rec):
    u = rec["unique"]
    return {"rows": rec["rows"], "unique": len(u), "dups": rec["dups"],
            "invalid": rec["invalid"], "torn": rec["torn"], "missing": 0,
            "capped": rec["capped"], "cap_ne": rec["cap_ne"],
            "files": rec["files"]}
def cell_counts(rows):
    c = {"n": 0, "capped": 0, "a1": 0, "a2": 0, "both": 0, "neither": 0,
         "conflict": 0, "none": 0}
    for r in rows:
        c["n"] += 1
        if r.get("capped"):
            c["capped"] += 1
        k = {"a1": "a1", "a2": "a2", "both": "both", "neither": "neither",
             "conflict": "conflict", "none": "none"}.get(r.get("cls"), "none")
        c[k] += 1
    return c
