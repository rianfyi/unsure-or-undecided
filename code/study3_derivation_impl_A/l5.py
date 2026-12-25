"""Leg-S S5 premium share (spec 6)."""
import numpy as np
from u import M25
def s5(Ng, Eg, miss):
    def stat(Ns, Es):
        tm = [sum(lx - lu for lu, lx in Ns[g]) / len(Ns[g]) for g in Ns if Ns[g]]
        th = float(np.mean(tm)) if tm else None
        pg = {g: sum(lu for lu, lx in Ns.get(g, [])) / len(Ns[g]) -
              sum(Es.get(g, [])) / len(Es[g]) for g in Ns
              if Ns.get(g) and Es.get(g)}
        pi = float(np.mean(list(pg.values()))) if pg else None
        L = -th - 0.25 * pi if (th is not None and pi is not None) else None
        return th, pi, L
    th, pi, L = stat(Ng, Eg)
    rng = np.random.default_rng(3500)
    B = 10000
    pis, Lst = [], []
    for _ in range(B):
        Ns = {g: [Ng[g][i] for i in rng.integers(0, len(Ng[g]), len(Ng[g]))]
              for g in Ng if Ng[g]}
        Es = {g: [Eg[g][i] for i in rng.integers(0, len(Eg[g]), len(Eg[g]))]
              for g in Eg if Eg[g]}
        t2, p2, L2 = stat(Ns, Es)
        pis.append(p2)
        Lst.append(L2)
    pis = np.array(pis, dtype=np.float64)
    Lst = np.array(Lst, dtype=np.float64)
    pi_lb = 2 * pi - float(np.quantile(pis, 0.975, method="linear"))
    pi_ub = 2 * pi - float(np.quantile(pis, 0.025, method="linear"))
    L_lb = 2 * L - float(np.quantile(Lst, 0.975, method="linear"))
    L_ub = 2 * L - float(np.quantile(Lst, 0.025, method="linear"))
    S = L - 0
    p = float((1 + int(np.sum((Lst - L) >= S))) / (B + 1))
    ap = bool(pi_lb > M25)
    hb = bool(L_lb > 0)
    hd = bool(p < 0.025) and ap
    return {"pi": pi, "pi_lb": pi_lb, "pi_ub": pi_ub, "L": L, "L_lb": L_lb,
            "L_ub": L_ub, "p": p, "hold": bool(hd), "hold_b": bool(hb),
            "discord": bool(hd != hb), "applicable": bool(ap)}
