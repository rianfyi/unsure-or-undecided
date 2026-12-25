"""Leg-S per-basis values + S-run (spec 6)."""
import math
import numpy as np
import ls
import l5
from sw import build, _fail
from u import M25
def s_vals(Ew, Nw, xarm, b, capmode="prim"):
    def cost(rs):
        vs = []
        for r in rs:
            v = r["b"][b]
            if v is None:
                return None
            if capmode == "cap2" and r.get("cap"):
                v = v * 2
            vs.append(v)
        return vs
    def ok(rs):
        return [r for r in rs if capmode != "capx" or not r.get("cap")]
    s1g, s2g, s3g, s4g = {}, {}, {}, {}
    Ng, Eg = {}, {}
    miss1 = miss2 = 0
    for (g, w), d in Ew.items():
        xu, uu = ok(d.get(xarm, [])), ok(d.get("U", []))
        if not xu or not uu:
            miss1 += 1
            continue
        reps = sorted(set(r.get("rep", 0) for r in xu + uu))
        df, rto, luE = [], [], []
        for rp in reps:
            xr = [r for r in xu if r.get("rep", 0) == rp]
            ur = [r for r in uu if r.get("rep", 0) == rp]
            df.append(float(any(_fail(r) for r in xr)) - float(any(_fail(r) for r in ur)))
            cx, cu = cost(xr), cost(ur)
            if cx and cu and sum(cx) > 0 and sum(cu) > 0:
                t1 = [r for r in xr if r.get("twin") == 1]
                t2 = [r for r in xr if r.get("twin") == 2]
                u1 = [r for r in ur if r.get("twin") == 1]
                u2 = [r for r in ur if r.get("twin") == 2]
                if t1 and t2 and u1 and u2:
                    mx = (math.log(sum(r["b"][b] for r in t1) / len(t1)) +
                          math.log(sum(r["b"][b] for r in t2) / len(t2))) / 2
                    mu = (math.log(sum(r["b"][b] for r in u1) / len(u1)) +
                          math.log(sum(r["b"][b] for r in u2) / len(u2))) / 2
                    rto.append(mx - mu)
                    luE.append(mu)
        if df:
            s1g.setdefault(g, []).append(float(np.mean(df)))
        if rto:
            s4g.setdefault(g, []).append(float(np.mean(rto)))
        if luE:
            Eg.setdefault(g, []).append(float(np.mean(luE)))
    for (g, w), d in Nw.items():
        xu, uu = ok(d.get(xarm, [])), ok(d.get("U", []))
        if not xu or not uu:
            miss2 += 1
            continue
        reps = sorted(set(r.get("rep", 0) for r in xu + uu))
        lr, cf, lu = [], [], []
        for rp in reps:
            cx = cost([r for r in xu if r.get("rep", 0) == rp])
            cu = cost([r for r in uu if r.get("rep", 0) == rp])
            if cx and cu and sum(cx) > 0 and sum(cu) > 0:
                lr.append(math.log(sum(cx) / len(cx)) - math.log(sum(cu) / len(cu)))
                lu.append(math.log(sum(cu) / len(cu)))
            cf.append(1.0 if any(r.get("cls") == "CONFLICT" for r in xu
                                 if r.get("rep", 0) == rp) else 0.0)
        if lr:
            s2g.setdefault(g, []).append(float(np.mean(lr)))
            Ng.setdefault(g, []).append((float(np.mean(lu)), float(np.mean(lu)) + float(np.mean(lr))))
        if cf:
            s3g.setdefault(g, []).append(float(np.mean(cf)))
    return s1g, s2g, s3g, s4g, Ng, Eg, miss1, miss2
def run(Ew, Nw, xarm="ET-3", capmode="prim"):
    S = {}
    for b in ("C", "R", "A"):
        s1g, s2g, s3g, s4g, Ng, Eg, m1, m2 = s_vals(Ew, Nw, xarm, b, capmode)
        S[(b, "S1")] = (ls.s1(s1g, m1), m1)
        S[(b, "S2")] = (ls.s2s4(s2g, m2, -M25, -M25), m2)
        S[(b, "S4")] = (ls.s2s4(s4g, m1, M25, M25), m1)
        S[(b, "S5")] = (l5.s5(Ng, Eg, m2), m2)
        if b == "C":
            S[("C", "S3")] = (ls.s3(s3g, m2), m2)
    return S
