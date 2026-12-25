"""Verdicts, Holm, falsifiers, labels, families, headline (spec 7,8,10)."""
import math
from u import M25
def hrule(gates_pass, consts, rej_consts=None):
    if not gates_pass:
        return "UNTESTED", 1.0
    ps = [c["p"] if c["p"] is not None else None for c in consts]
    if any(p is None for p in ps):
        return "NOT_COMPUTABLE", 1.0
    p = max(ps)
    if all(c["hold"] for c in consts):
        return "HOLDS", p
    if rej_consts is not None and all(c["rev"] for c in rej_consts):
        return "REVERSED", p
    return "INCONCLUSIVE", p
def bhold(lb, m, rev=False):
    if lb is None:
        return False
    return lb > m if not rev else lb < m
def holm(ps, order):
    m = len(ps)
    s = sorted(range(m), key=lambda i: (ps[i], order[i]))
    rej = [False] * m
    for rank, i in enumerate(s, 1):
        if ps[i] < 0.025 / (m - rank + 1) and all(rej[j] for j in s[:rank - 1]):
            rej[i] = True
        else:
            break
    return rej
def cascade(n1hold):
    return (not n1hold)
def verdict_for(status_run, omitted, casc, rule, hold, rev, labels):
    if not status_run:
        return "NOT_RUN"
    if casc:
        return "NOT_APPLICABLE"
    return rule
def fam_verdict(hs, fals_fired):
    need = ["N1", "N2", "N3", "N4", "N5Q", "N6W", "N6Q", "N8W", "N9W"]
    hs = {k: hs.get(k, {}) for k in need}
    if hs["N1"].get("rev"):
        return "CONTRADICTED", "N1"
    if hs["N1"].get("hold") and hs["N2"].get("rev"):
        return "CONTRADICTED", "N2"
    if hs["N1"].get("hold") and hs["N2"].get("hold"):
        for k in ("N3", "N4", "N6W", "N8W"):
            if hs[k].get("rev"):
                return "CONTRADICTED", k
        if hs["N9W"].get("rev"):
            return "CONTRADICTED", "N9W"
    for k in ("N5Q", "N6Q"):
        if hs[k].get("rev"):
            return "CONTRADICTED", k
    if fals_fired:
        return "CONTRADICTED", "F5"
    ok = all(hs[k].get("hold") for k in need)
    if ok and not fals_fired:
        return "SUPPORTED", ""
    return "NOT SUPPORTED", ""
RIV = {"N1": "-", "N2": "PL", "N3": "AU", "N4": "ST", "N6W": "CE/ST",
       "N8W": "IM/ST/CE", "N9W": "IM-or-VS/AU", "N5Q": "SS", "N6Q": "ST"}
def headline(i_ok, ii_ok, iii_ok):
    if i_ok and ii_ok and iii_ok:
        return "Deciding, Not Knowing"
    return "What Removes the Reasoning Cost of Conflicting Sources?"
