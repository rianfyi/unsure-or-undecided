"""c23 N6W23 + P70 N6W70 (spec 3.6)."""
from u import M25
from ln import hyd, sh
import mz
def _n6w(al, b):
    d = hyd(al, "P", "PD", ">>", False)[b]
    g1 = sh(al, "F_PD")[b]["gate"] == "PASS"
    g2 = sh(al, "VAL_P")[b]["gate"] == "PASS"
    h = d["lb"] is not None and d["lb"] > M25 and d["p"] is not None and d["p"] < 0.025
    r = d["ub"] is not None and d["ub"] < M25
    if not (g1 and g2):
        return ("UNTESTED", 1.0, False, False)
    p = d["p"] if d["p"] is not None else 1.0
    if h:
        return ("HOLDS", p, True, False)
    if r:
        return ("REVERSED", p, False, True)
    return ("INCONCLUSIVE", p, False, False)
def c23(aria, R):
    st = mz.build(aria, R)
    out = {}
    for rd in ("prim", "cap2", "capx"):
        al = st["arts"][("all", rd)]
        out[rd] = {b: _n6w(al, b) for b in ("C", "R", "A")}
    d = hyd(st["arts"][("all", "prim")], "P", "PD", ">>", False)
    m = {b: d[b]["mean"] for b in ("C", "R", "A")}
    g = {k: st["shares"][("all", "prim")][k] for k in ("F_PD", "VAL_P")}
    return {"st": st, "N6W23": out, "mean": m, "gates": g}
def p70(aria47, aria23, R):
    merged = dict(aria47)
    for a, v in aria23.items():
        assert a not in merged
        merged[a] = v
    st = mz.build(merged, R)
    out = {}
    for rd in ("prim", "cap2", "capx"):
        al = st["arts"][("all", rd)]
        out[rd] = {b: _n6w(al, b) for b in ("C", "R", "A")}
    return {"st": st, "N6W70": out}
def unstable(g47, mean47, g23, mean23):
    ok47 = g47["F_PD"]["C"]["gate"] == "PASS" and g47["VAL_P"]["C"]["gate"] == "PASS"
    ok23 = g23["F_PD"]["C"]["gate"] == "PASS" and g23["VAL_P"]["C"]["gate"] == "PASS"
    if not (ok47 and ok23):
        return False
    if mean47 is None or mean23 is None or mean47 == 0 or mean23 == 0:
        return False
    return (mean47 > 0) != (mean23 > 0)
