"""Leg-S JSON leaves (spec 6,10)."""
import js
def assemble(S, core, calls):
    O = {}
    d1, m1 = S.get(("C", "S1"), ({}, 0))
    O["S.S1"] = {"theta": d1.get("mean", d1.get("theta")), "G1": d1.get("G1"),
                 "G2": d1.get("G2"), "G3": d1.get("G3"), "n": d1.get("n"),
                 "miss": m1, "lb": d1.get("lb"), "ub": d1.get("ub"),
                 "p": d1.get("p"), "hold": bool(d1.get("hold")),
                 "hold_b": bool(d1.get("hold_b")),
                 "discord": bool(d1.get("discord")), "deg": d1.get("deg"),
                 "b": d1.get("b"), "ub_cp": d1.get("ub_cp")}
    for b in ("C", "R", "A"):
        for k in ("S2", "S4"):
            d, miss = S.get((b, k), ({}, 0))
            O["S.%s.%s" % (k, b)] = {
                "theta": d.get("theta"), "G1": d.get("G1"),
                "G2": d.get("G2"), "G3": d.get("G3"), "n": d.get("n"),
                "miss": miss, "lb": d.get("lb"), "ub": d.get("ub"),
                "p": d.get("p"), "hold": bool(d.get("hold")),
                "hold_b": bool(d.get("hold_b")),
                "discord": bool(d.get("discord")), "deg": d.get("deg")}
    d, miss = S.get(("C", "S3"), ({}, 0))
    O["S.S3"] = {"mean": d.get("mean"), "G1": d.get("G1"), "G2": d.get("G2"),
                 "G3": d.get("G3"), "n": d.get("n"), "miss": miss,
                 "lo": d.get("lo"), "hi": d.get("hi"), "p": d.get("p"),
                 "hold": bool(d.get("hold")), "hold_b": bool(d.get("hold_b")),
                 "discord": bool(d.get("discord")), "deg": d.get("deg"),
                 "k": d.get("k"), "cp_lo": d.get("cp_lo"),
                 "per_g": d.get("per_g", {})}
    for b in ("C", "R", "A"):
        d = (S.get((b, "S5"), (S.get(("C", "S5"), ({}, 0))[0], 0)))[0]
        O["S.S5.%s" % b] = {"pi": d.get("pi"), "pi_lb": d.get("pi_lb"),
                            "pi_ub": d.get("pi_ub"), "L": d.get("L"),
                            "L_lb": d.get("L_lb"), "L_ub": d.get("L_ub"),
                            "p": d.get("p"), "hold": bool(d.get("hold")),
                            "hold_b": bool(d.get("hold_b")),
                            "discord": bool(d.get("discord")),
                            "applicable": bool(d.get("applicable"))}
    O["S.CORE"] = core
    O["S.calls"] = calls
    O["S.S6"] = {"note": "descriptive"}
    for x in ("U", "ET-1", "ET-3"):
        for i in range(21):
            O["S.curve.%s.%.2f" % (x, i * 0.05)] = {"ar": None, "tok": None,
                                                    "lo": None, "hi": None}
    O["S.nb"] = []
    return O
