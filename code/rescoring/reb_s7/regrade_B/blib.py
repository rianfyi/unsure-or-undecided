"""S545-B shared grading + stats (implementation B regrade).

Stored path: HF1 (+HF2+H1-clean for gpt-oss) then frozen grader, NO x3.
Regraded path: identical + x3_normalize after HF1/HF2, before grader.
Writes nothing on import. New files only under analysis/reb_s7/regrade_B/.
"""
import importlib.util as _U
import math as _math
import os as _os

import numpy as _np

HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT = "/path/to/repo"


def _load(name, path):
    spec = _U.spec_from_file_location(name, path)
    mod = _U.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H1 = _load("b_h1", ROOT + "/analysis/arbq/test/clean_hf1.py")
H2 = _load("b_h2", ROOT + "/analysis/arbq/test/clean_hf2.py")
X3 = _load("b_x3", ROOT + "/analysis/arbq2/x3_normalize.py")
GR = _load("b_gr", ROOT + "/analysis/arbq/dev_readout/arbq_grade.py")
G2 = _load("b_g2", ROOT + "/analysis/reb_r2/grade_r2.py")
MF = _load("b_mf", ROOT + "/analysis/arbn3/arbn_match_frozen.py")

_FIN = "<|channel|>final<|message|>"


def qd_text(text, is_gpt, use_x3):
    """HF1 (+HF2 for gpt-oss) then optional x3. Mirrors tx.qd_class."""
    t = H1.clean_text(text or "")
    if is_gpt:
        t = H2.clean_hf2_text(t)
        t = H1.clean_text(t)
    if use_x3:
        t = X3.x3_normalize(t)
    return t


def qd_class(text, cands, is_gpt, use_x3):
    """(class, content) via frozen arbq grader. No cap logic here."""
    t = qd_text(text, is_gpt, use_x3)
    c, content = GR.grade(t, cands)
    return c, (content or "")


def r2_class(text, cands, is_gpt, use_x3):
    """grade_r2 (UNSURE-aware) on the same cleaned text."""
    t = qd_text(text, is_gpt, use_x3)
    return G2.grade_r2(t, cands)


def legn_class(text, a1, a2, is_gpt):
    """Study 3 path (already applies x3): tx.legn_class clone for audit."""
    import re as _re
    _AN = _re.compile(r"ANSWER\s*:", _re.IGNORECASE)
    t = H1.clean_text(text or "")
    nofinal = False
    if is_gpt:
        t = H1.clean_text(H2.clean_hf2_text(t))
        if _FIN not in (text or ""):
            nofinal = True
    else:
        if "</think>" not in t:
            return "none", "", nofinal
        t = t.split("</think>", 1)[1]
    t = X3.x3_normalize(t)
    lines = t.splitlines()
    best = None
    for ln in lines:
        if _AN.search(ln):
            best = _AN.split(ln, 1)[1]
    content = best.strip() if best is not None else ""
    if best is None:
        cands = [ln for ln in lines if ln.strip()]
        content = cands[-1].strip() if cands else ""
    if content == "":
        return "none", "", nofinal
    c = MF.classify(content, a1, a2)
    return (c if c != "neither" else "neither"), content, nofinal


def costs(row):
    """(C, R, A, nosplit) clone of tx.costs."""
    try:
        ct = int(row.get("completion_tokens"))
    except Exception:
        ct = None
    try:
        rt = int(row.get("reasoning_tokens"))
    except Exception:
        rt = None
    try:
        at = int(row.get("answer_tokens"))
    except Exception:
        at = None
    C = max(1, ct) if ct is not None else None
    tc = row.get("think_closed", True)
    nosplit = (tc is False) or ("reasoning_tokens" not in row)
    R = C if nosplit else (max(1, rt) if rt is not None else None)
    A = max(1, at) if at is not None else None
    return C, R, A, bool(nosplit)


def is_capped(row, cap):
    return row.get("finish_reason") == "length" or (
        isinstance(row.get("completion_tokens"), int)
        and row["completion_tokens"] >= cap
    )


def parse_twin(v):
    if v in (1, "1", "a", "Ea", "E1", "Elo"):
        return 1
    if v in (2, "2", "b", "Eb", "E2", "Ehi"):
        return 2
    return None


# ---- world-cluster bootstrap (clone of deriv_A u.boot) ----
BOOT_SEED = 3500
BOOT_B = 10000


def boot(theta, vg, s, m, frame_n=50, seed=BOOT_SEED, B=BOOT_B, kind="c"):
    rng = _np.random.default_rng(seed)
    stars = _np.empty(B, dtype=_np.float64)
    order = ("G1", "G2", "G3")
    for b in range(B):
        ms = []
        for g in order:
            v = vg.get(g)
            n = len(v) if v is not None else frame_n
            idx = rng.integers(0, n, n)
            if v is not None:
                ms.append(float(_np.mean(_np.asarray(v)[idx])))
        stars[b] = float(_np.mean(ms)) if ms else float("nan")
    o = {"theta": theta, "lb": None, "ub": None, "lo": None, "hi": None,
         "p": None, "deg": None}
    used = [vg[g] for g in order if vg.get(g) is not None]
    if not used or theta is None or (not _math.isfinite(theta)):
        return o, stars
    if kind == "c":
        q975 = float(_np.quantile(stars, 0.975, method="linear"))
        q025 = float(_np.quantile(stars, 0.025, method="linear"))
        o["lb"] = 2 * theta - q975
        o["ub"] = 2 * theta - q025
        S = s * (theta - m)
        cnt = int(_np.sum(s * (stars - theta) >= S))
        o["p"] = float((1 + cnt) / (B + 1))
    else:
        o["lo"] = float(_np.quantile(stars, 0.025, method="linear"))
        o["hi"] = float(_np.quantile(stars, 0.975, method="linear"))
    flat = [x for v in used for x in v]
    o["deg"] = bool(len(set(float(x) for x in flat)) == 1)
    return o, stars


def _genmeans(vg):
    return {g: float(_np.mean(v)) for g, v in vg.items() if v}


def ls_s1(vg, miss):
    from scipy.stats import binom as _bin, beta as _beta
    o = {"theta": None, "lb": None, "ub": None, "p": None, "deg": None,
         "G1": None, "G2": None, "G3": None, "n": sum(len(v) for v in vg.values()),
         "miss": miss, "hold": False, "hold_b": False, "discord": False}
    gm = _genmeans(vg)
    o["theta"] = float(_np.mean(list(gm.values()))) if gm else None
    for g, m_ in gm.items():
        o[g] = m_
    if miss > 0 or not vg:
        o["mean"] = o.pop("theta")
        o["b"] = None
        o["ub_cp"] = None
        return o
    bo, _ = boot(o["theta"], vg, -1, 0.05, 50)
    o.update({k: bo[k] for k in ("lb", "ub", "p", "deg")})
    o["hold"] = bool(o["p"] is not None and o["p"] < 0.025)
    if (o["deg"] and miss == 0) or (miss == 0 and o.get("lb") is None):
        flat = [x for v in vg.values() for x in v]
        b = sum(1 for x in flat if x > 0)
        n = 300
        if b <= 0:
            ub = float(_beta.ppf(0.975, 1, n))
        elif b >= n:
            ub = 1.0
        else:
            ub = float(_beta.ppf(0.975, b + 1, n - b))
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
    o["mean"] = o.pop("theta")
    return o


def ls_s2s4(vg, miss, m, fail_lb):
    o = {"theta": None, "lb": None, "ub": None, "p": None, "deg": None,
         "G1": None, "G2": None, "G3": None, "n": sum(len(v) for v in vg.values()),
         "miss": miss, "hold": False, "hold_b": False, "discord": False}
    gm = _genmeans(vg)
    o["theta"] = float(_np.mean(list(gm.values()))) if gm else None
    for g, m_ in gm.items():
        o[g] = m_
    if miss > 0 or not vg:
        return o
    bo, _ = boot(o["theta"], vg, -1, m, 50)
    o.update({k: bo[k] for k in ("lb", "ub", "p", "deg")})
    o["hold"] = bool(o["p"] is not None and o["p"] < 0.025)
    o["hold_b"] = bool(o["ub"] is not None and o["ub"] < m)
    o["fail"] = bool(o["lb"] is not None and o["lb"] > fail_lb)
    o["discord"] = bool(o["hold"] != o["hold_b"])
    return o


def ls_s3(vg, miss):
    gm = _genmeans(vg)
    th = float(_np.mean(list(gm.values()))) if gm else None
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
        o["cp_lo"] = float(0.025 ** (1.0 / n))
    o["hold_b"] = bool(o["lo"] is not None and o["lo"] > 0.80)
    o["fail"] = bool(o["hi"] is not None and o["hi"] < 0.80)
    o["discord"] = bool(o["hold"] != o["hold_b"])
    return o


# ---- transfer world assembly (clone of deriv_A sw/sz, rows carry meta) ----
M25 = _math.log(4 / 3)


def _exp_side(row):
    cands = row["_cands"]
    g = str(row.get("gold", "NONE"))
    if g == str(cands.get("a")):
        return "a"
    if g == str(cands.get("b")):
        return "b"
    return None


def _fail_r(r):
    if r.get("cap"):
        return 1.0
    ex = _exp_side(r)
    if ex is None or r.get("cls") != ex:
        return 1.0
    return 0.0


def prep_row(row, use_x3, cap, is_gpt):
    """Grade one transfer row. Returns dict or None if unusable."""
    meta = row.get("meta") or {}
    cands = meta.get("candidates") or {}
    cls, content = qd_class(row.get("text"), cands, is_gpt, use_x3)
    C, R, A, ns = costs(row)
    if C is None:
        return None
    return {"g": meta.get("generator"), "s": meta.get("stratum"),
            "w": str(row.get("doc")), "arm": meta.get("arm"),
            "twin": parse_twin(meta.get("twin")),
            "cls": cls, "content": content, "cap": is_capped(row, cap),
            "C": C, "R": R, "A": A, "rep": row.get("rep", 0),
            "_cands": {"a": str(cands.get("a", "")), "b": str(cands.get("b", ""))},
            "gold": row.get("gold", "NONE"), "key": row.get("key")}


def build_worlds(prepped, xarm="ET-3"):
    Ew, Nw = {}, {}
    for r in prepped:
        if r["arm"] not in (xarm, "U", "ET-1"):
            continue
        if r["s"] == "E" and r["twin"] is None:
            continue
        key = (r["g"], r["w"])
        if r["s"] == "E":
            Ew.setdefault(key, {}).setdefault(r["arm"], []).append(r)
        elif r["s"] == "N":
            Nw.setdefault(key, {}).setdefault(r["arm"], []).append(r)
    return Ew, Nw


def s_vals(Ew, Nw, xarm, b, capmode="prim"):
    def cost(rs):
        vs = []
        for r in rs:
            v = {"C": r["C"], "R": r["R"], "A": r["A"]}[b]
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
            df.append(float(any(_fail_r(r) for r in xr)) - float(any(_fail_r(r) for r in ur)))
            cx, cu = cost(xr), cost(ur)
            if cx and cu and sum(cx) > 0 and sum(cu) > 0:
                t1 = [r for r in xr if r.get("twin") == 1]
                t2 = [r for r in xr if r.get("twin") == 2]
                u1 = [r for r in ur if r.get("twin") == 1]
                u2 = [r for r in ur if r.get("twin") == 2]
                if t1 and t2 and u1 and u2:
                    mx = (_math.log(sum(v for v in cost(t1)) / len(t1)) +
                          _math.log(sum(v for v in cost(t2)) / len(t2))) / 2
                    mu = (_math.log(sum(v for v in cost(u1)) / len(u1)) +
                          _math.log(sum(v for v in cost(u2)) / len(u2))) / 2
                    rto.append(mx - mu)
                    luE.append(mu)
        if df:
            s1g.setdefault(g, []).append(float(_np.mean(df)))
        if rto:
            s4g.setdefault(g, []).append(float(_np.mean(rto)))
        if luE:
            Eg.setdefault(g, []).append(float(_np.mean(luE)))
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
                lr.append(_math.log(sum(cx) / len(cx)) - _math.log(sum(cu) / len(cu)))
                lu.append(_math.log(sum(cu) / len(cu)))
            cf.append(1.0 if any(r.get("cls") == "CONFLICT" for r in xu
                                 if r.get("rep", 0) == rp) else 0.0)
        if lr:
            s2g.setdefault(g, []).append(float(_np.mean(lr)))
            Ng.setdefault(g, []).append((float(_np.mean(lu)), float(_np.mean(lu)) + float(_np.mean(lr))))
        if cf:
            s3g.setdefault(g, []).append(float(_np.mean(cf)))
    return s1g, s2g, s3g, s4g, Ng, Eg, miss1, miss2


def sz_run(Ew, Nw, xarm="ET-3", capmode="prim"):
    S = {}
    for b in ("C", "R", "A"):
        s1g, s2g, s3g, s4g, Ng, Eg, m1, m2 = s_vals(Ew, Nw, xarm, b, capmode)
        S[(b, "S1")] = (ls_s1(s1g, m1), m1)
        S[(b, "S2")] = (ls_s2s4(s2g, m2, -M25, -M25), m2)
        S[(b, "S4")] = (ls_s2s4(s4g, m1, M25, M25), m1)
        if b == "C":
            S[("C", "S3")] = (ls_s3(s3g, m2), m2)
    return S


# ---- diag clones (frozen grading + repmean stats + bootstrap curves) ----
def diag_cls(row, model):
    """Clone of diag_grade_frozen.fcls (no x3)."""
    t = H1.clean_text(row.get("text") or "")
    if model != "qwen":
        t = H1.clean_text(H2.clean_hf2_text(t))
    c = (row.get("meta") or {}).get("candidates", {}) or {}
    k, _ = GR.grade(t, {"a": str(c.get("a", "")), "b": str(c.get("b", ""))})
    return k


def diag_cls_x3(row, model):
    t = H1.clean_text(row.get("text") or "")
    if model != "qwen":
        t = H1.clean_text(H2.clean_hf2_text(t))
    t = X3.x3_normalize(t)
    c = (row.get("meta") or {}).get("candidates", {}) or {}
    k, _ = GR.grade(t, {"a": str(c.get("a", "")), "b": str(c.get("b", ""))})
    return k


def diag_exp_side(row):
    c = (row.get("meta") or {}).get("candidates", {}) or {}
    g = str(row.get("gold", ""))
    if g == str(c.get("a", "")):
        return "a"
    if g == str(c.get("b", "")):
        return "b"
    return None


def diag_capped(row, cap=126976):
    if row.get("finish_reason") == "length":
        return True
    try:
        return int(row.get("completion_tokens", 0)) >= cap
    except Exception:
        return False


def diag_ok(row, model, cls=None):
    if diag_capped(row):
        return False
    return (cls if cls is not None else diag_cls(row, model)) == diag_exp_side(row)


def diag_failclass(row, model, cls=None):
    if diag_capped(row):
        return "capped"
    c = cls if cls is not None else diag_cls(row, model)
    if c == diag_exp_side(row):
        return "correct"
    if c == "CONFLICT":
        return "CONFLICT"
    if c == "BOTH":
        return "BOTH"
    if c == "NONE":
        return "NONE"
    return "other value"


def _repmean(rows, fn):
    reps = sorted(set(r.get("rep", 0) for r in rows))
    return float(_np.mean([fn([r for r in rows if r.get("rep", 0) == rp]) for rp in reps]))


def diag_wstats(E, N, model, use_x3=False):
    """E/N: {(G,w,arm): [rows]}. Returns W dict like part1.wstats."""
    clsfn = diag_cls_x3 if use_x3 else diag_cls
    W = {}
    for (G, w, arm), rs in E.items():
        cl = {id(r): clsfn(r, model) for r in rs}
        fail = _repmean(rs, lambda q: 1.0 if any(not diag_ok(r, model, cl[id(r)]) for r in q) else 0.0)
        tok = float(_np.mean([int(r.get("completion_tokens", 0)) for r in rs]))
        W.setdefault(("E", arm, G), []).append((fail, tok))
    for (G, w, arm), rs in N.items():
        cl = {id(r): clsfn(r, model) for r in rs}
        conf = _repmean(rs, lambda q: 1.0 if any(cl[id(r)] == "CONFLICT" for r in q) else 0.0)
        tok = float(_np.mean([int(r.get("completion_tokens", 0)) for r in rs]))
        W.setdefault(("N", arm, G), []).append((conf, tok))
    return {k: _np.array(v) for k, v in W.items()}


def diag_boot(W, arms, seed=3500, B=10000):
    GS = ["G1", "G2", "G3"]
    rng = _np.random.default_rng(seed)
    idx = {(s, a, g): (W[(s, a, g)][:, 0], W[(s, a, g)][:, 1], len(W[(s, a, g)]))
           for s, a, g in [(s, a, g) for s in ("E", "N") for a in arms for g in GS]
           if (s, a, g) in W}
    S = {a: {"e": _np.empty(B), "h": _np.empty(B), "mE": _np.empty(B), "mN": _np.empty(B)} for a in arms}
    for b in range(B):
        for a in arms:
            S[a]["e"][b] = _np.mean([_np.mean(idx[("E", a, g)][0][rng.integers(0, idx[("E", a, g)][2], idx[("E", a, g)][2])]) for g in GS])
            S[a]["mE"][b] = _np.mean([_np.mean(idx[("E", a, g)][1][rng.integers(0, idx[("E", a, g)][2], idx[("E", a, g)][2])]) for g in GS])
            S[a]["h"][b] = _np.mean([_np.mean(idx[("N", a, g)][0][rng.integers(0, idx[("N", a, g)][2], idx[("N", a, g)][2])]) for g in GS])
            S[a]["mN"][b] = _np.mean([_np.mean(idx[("N", a, g)][1][rng.integers(0, idx[("N", a, g)][2], idx[("N", a, g)][2])]) for g in GS])
    return S


def diag_gmean(W, s, arm, col):
    GS = ["G1", "G2", "G3"]
    return float(_np.mean([_np.mean(W[(s, arm, g)][:, col]) for g in GS if (s, arm, g) in W]))


def diag_curve(E, N, model, arms, use_x3=False, seed=3500, B=10000):
    W = diag_wstats(E, N, model, use_x3)
    pt = {a: {"e": diag_gmean(W, "E", a, 0), "h": diag_gmean(W, "N", a, 0),
              "mE": diag_gmean(W, "E", a, 1), "mN": diag_gmean(W, "N", a, 1)} for a in arms}
    S = diag_boot(W, arms, seed, B)
    grid, P = [], [round(i * 0.05, 2) for i in range(21)]
    both, pstar = [], None
    for p in P:
        cell = {"p": p, "arms": {}}
        for a in arms:
            ar = (1 - p) * (1 - pt[a]["e"]) + p * pt[a]["h"]
            tk = (1 - p) * pt[a]["mE"] + p * pt[a]["mN"]
            Ab = (1 - p) * (1 - S[a]["e"]) + p * S[a]["h"]
            Tb = (1 - p) * S[a]["mE"] + p * S[a]["mN"]
            cell["arms"][a] = {"ar": ar, "ar_lo": float(_np.quantile(Ab, 0.025)),
                "ar_hi": float(_np.quantile(Ab, 0.975)), "tok": tk,
                "tok_lo": float(_np.quantile(Tb, 0.025)), "tok_hi": float(_np.quantile(Tb, 0.975))}
        grid.append(cell)
        u, x = cell["arms"]["U"], cell["arms"]["ET-3"]
        if pstar is None and x["tok"] < u["tok"]:
            pstar = p
        if x["tok"] <= u["tok"] and x["ar"] >= u["ar"]:
            both.append(p)
    return {"model": model, "B": B, "seed": seed, "point": pt, "grid": grid,
            "p_star": pstar, "both_range": both,
            "nE": sum(1 for k in E), "nN": sum(1 for k in N)}


def diag_failclasses(E, model, use_x3=False):
    from collections import Counter as _C
    clsfn = diag_cls_x3 if use_x3 else diag_cls
    fc = {}
    for arm in ("U", "ET-3"):
        rc, worlds, fails = _C(), 0, 0
        for (G, w, a), rs in E.items():
            if a != arm:
                continue
            worlds += 1
            cl = {id(r): clsfn(r, model) for r in rs}
            bad = [r for r in rs if not diag_ok(r, model, cl[id(r)])]
            if bad:
                fails += 1
            for r in bad:
                c = cl[id(r)]
                fc_arm = c if c in ("CONFLICT", "BOTH", "NONE", "capped") else "other value"
                rc[fc_arm] += 1
        fc[arm] = {"fail_rows_by_class": dict(sorted(rc.items())), "fail_worlds": fails, "n_worlds": worlds}
    return fc




