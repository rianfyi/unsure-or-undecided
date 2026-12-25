"""c23/P70 leaves + N6W23/N6W70 H entries (spec 3.6,10)."""
import js
import hf
from ln import hyd as _h, sh as _sh
def leaves(st23, n6w23, st70, n6w70, aria23, rdiv_na):
    O = {}
    for arm in ("D", "P", "PD"):
        for e in ("contra", "agree_1", "agree_2"):
            rs = [r for aids in aria23.values() for (a2, e2), r2 in aids.items()
                  for r in r2 if a2 == arm and e2 == e]
            O["C23.cell.%s.%s" % (arm, e)] = js.Tc(js.cell_counts(rs))
    for aid, arms in aria23.items():
        d0 = st23["acom"][(aid, "prim")] if (aid, "prim") in st23["acom"] else {}
        for arm in ("D", "P", "PD"):
            for b in ("C", "R", "A"):
                d = d0.get((arm, b), {})
                for k in ("mu_c", "mu_a1", "mu_a2", "mu_g", "LR", "F", "VAL"):
                    O["C23.art.%s.%s.%s.%s" % (aid, arm, b, k)] = d.get(k)
    O["C23.incomplete"] = []
    for rd in ("prim", "cap2", "capx"):
        for b in ("C", "R", "A"):
            al = st23["arts"][("all", rd)]
            O["C23.%s.%s.d.P-PD" % (rd, b)] = js.Tt(_h(al, "P", "PD", ">>", False)[b])
            O["C23.%s.%s.s" % (rd, b)] = \
                {k: js.Ts(_sh(al, k)[b]) for k in ("F_D", "F_PD", "VAL_P")}
            O["C23.%s.%s.h.N6W23" % (rd, b)] = js.Th(*n6w23[rd][b][:2])
            al7 = st70["arts"][("all", rd)]
            O["P70.%s.%s.d.P-PD" % (rd, b)] = js.Tt(_h(al7, "P", "PD", ">>", False)[b])
            O["P70.%s.%s.s" % (rd, b)] = \
                {k: js.Ts(_sh(al7, k)[b]) for k in ("F_PD", "VAL_P")}
            O["P70.%s.%s.h.N6W70" % (rd, b)] = js.Th(*n6w70[rd][b][:2])
    import mx
    O["C23.nb"] = mx.nb(aria23)
    return O
def hentries(n6w23, n6w70, run, rdiv_na):
    H = {}
    for h, R in (("N6W23", n6w23), ("N6W70", n6w70)):
        rule, p, hold, rev = R["prim"]["C"]
        rc = R["prim"]["C"][0] != R["prim"]["R"][0]
        lab = []
        if rc and not rdiv_na:
            lab.append("R-DIVERGENT")
        rd = "R n/a" if rdiv_na else bool(rc)
        e = hf.h_entry(h, rule, p, run, False, lab, True, True, None, rd)
        H[h] = (e, {"rule": rule, "p": p, "hold": e["hold"], "rev": e["rev"]})
    return H
