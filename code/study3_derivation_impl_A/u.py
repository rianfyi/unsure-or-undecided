"""Shared constants + statistics (key spec v3.3)."""
import math
import numpy as np
from scipy import stats as _st
M25 = math.log(4 / 3)
TAU = 0.80
BOOT_SEED = 3500
BOOT_B = 10000
GPTOSS = ("gptoss20b", "gptoss120b")
def cp(n):
    return 0.025 ** (1.0 / n)
def tcontrast(v, m, direction):
    v = [x for x in v if x is not None and math.isfinite(x)]
    n = len(v)
    o = {"n": n, "mean": None, "sd": None, "lb": None, "ub": None, "p": None}
    if n < 1:
        return o
    o["mean"] = float(np.mean(v))
    if n >= 2:
        o["sd"] = float(np.std(v, ddof=1))
        if o["sd"] and math.isfinite(o["sd"]):
            se = o["sd"] / math.sqrt(n)
            if n >= 3:
                q = float(_st.t.ppf(0.975, n - 1))
                o["lb"] = o["mean"] - q * se
                o["ub"] = o["mean"] + q * se
                z = (o["mean"] - m) / se
                o["p"] = float(_st.t.sf(z, n - 1)) if direction == ">>" else float(_st.t.cdf(z, n - 1))
    return o
def share_gate(vals, tau=TAU):
    vals = list(vals)
    n = len(vals)
    o = {"n": n, "mean": None, "sd": None, "lo": None, "hi": None,
         "deg": False, "k": None, "cp_lo": None, "gate": "NOT_COMPUTABLE"}
    if n < 1:
        return o
    o["mean"] = float(np.mean(vals))
    o["sd"] = float(np.std(vals, ddof=1)) if n >= 2 else 0.0
    deg = n >= 3 and o["sd"] == 0.0
    o["deg"] = bool(deg)
    if deg:
        k = sum(1 for x in vals if x > tau)
        o["k"] = int(k)
        o["cp_lo"] = float(cp(n))
        if k == n and o["cp_lo"] > tau:
            o["gate"] = "PASS"
        elif k == 0 and (1 - o["cp_lo"]) < tau:
            o["gate"] = "FAIL"
        else:
            o["gate"] = "UNRESOLVED"
        return o
    if n < 3:
        return o
    se = o["sd"] / math.sqrt(n)
    q = float(_st.t.ppf(0.975, n - 1))
    o["lo"] = o["mean"] - q * se
    o["hi"] = o["mean"] + q * se
    if o["lo"] > tau:
        o["gate"] = "PASS"
    elif o["hi"] < tau:
        o["gate"] = "FAIL"
    else:
        o["gate"] = "UNRESOLVED"
    return o
def boot(theta, vg, s, m, frame_n=50, seed=BOOT_SEED, B=BOOT_B, kind="c"):
    rng = np.random.default_rng(seed)
    stars = np.empty(B, dtype=np.float64)
    order = ("G1", "G2", "G3")
    for b in range(B):
        ms = []
        for g in order:
            v = vg.get(g)
            n = len(v) if v is not None else frame_n
            idx = rng.integers(0, n, n)
            if v is not None:
                ms.append(float(np.mean(np.asarray(v)[idx])))
        stars[b] = float(np.mean(ms)) if ms else float("nan")
    o = {"theta": theta, "lb": None, "ub": None, "lo": None, "hi": None,
         "p": None, "deg": None}
    used = [vg[g] for g in order if vg.get(g) is not None]
    if not used or theta is None or (not math.isfinite(theta)):
        return o, stars
    if kind == "c":
        q975 = float(np.quantile(stars, 0.975, method="linear"))
        q025 = float(np.quantile(stars, 0.025, method="linear"))
        o["lb"] = 2 * theta - q975
        o["ub"] = 2 * theta - q025
        S = s * (theta - m)
        cnt = int(np.sum(s * (stars - theta) >= S))
        o["p"] = float((1 + cnt) / (B + 1))
    else:
        o["lo"] = float(np.quantile(stars, 0.025, method="linear"))
        o["hi"] = float(np.quantile(stars, 0.975, method="linear"))
    flat = [x for v in used for x in v]
    o["deg"] = bool(len(set(float(x) for x in flat)) == 1)
    return o, stars
def cp_ub(b, n, cl=0.975):
    from scipy.stats import beta as _b
    if b <= 0:
        return float(_b.ppf(cl, 1, n))
    if b >= n:
        return 1.0
    return float(_b.ppf(cl, b + 1, n - b))
