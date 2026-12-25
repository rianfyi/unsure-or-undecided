"""Paired generator-stratified bootstrap for S534 impl A."""
from __future__ import annotations
import numpy as np

GENS = ("G1", "G2", "G3")
DRAWS = 10000
SEED = 3500
# R1: percentile rule is np.percentile default (linear), as in S530 (S533).


def make_idx(sizes: dict) -> dict:
    """sizes: (generator, stratum) -> n units. Draw order G1 E/N, G2, G3."""
    rng = np.random.default_rng(SEED)
    out = {}
    for g in GENS:
        for s in ("E", "N"):
            n = sizes[(g, s)]
            out[(g, s)] = rng.integers(0, n, size=(DRAWS, n))
    return out


def draws_of(vec, idx) -> np.ndarray:
    """Weighted resample means for one (generator, stratum) unit vector."""
    v = np.asarray(vec, dtype=float)
    w = np.zeros((DRAWS, len(v)))
    np.add.at(w, (np.arange(DRAWS)[:, None], idx), 1.0 / len(v))
    return w @ v


def pct_ci(draws):
    lo, hi = np.percentile(np.asarray(draws, dtype=float), [2.5, 97.5])
    return float(lo), float(hi)


def basic_ci(point, draws):
    lo_q, hi_q = np.percentile(np.asarray(draws, dtype=float),
                               [2.5, 97.5])
    return float(2 * point - hi_q), float(2 * point - lo_q)


def share_est(vals: dict, idx: dict, stratum: str):
    """Percentile CI share for one stratum or pooled E+N (2/3, 1/3)."""
    pts, drs = [], []
    for g in GENS:
        if stratum == "E+N":
            ve = np.asarray(vals[(g, "E")], float)
            vn = np.asarray(vals[(g, "N")], float)
            p = (2 / 3) * ve.mean() + (1 / 3) * vn.mean()
            d = (2 / 3) * draws_of(ve, idx[(g, "E")]) + \
                (1 / 3) * draws_of(vn, idx[(g, "N")])
        else:
            v = np.asarray(vals[(g, stratum)], float)
            p, d = v.mean(), draws_of(v, idx[(g, stratum)])
        pts.append(p)
        drs.append(d)
    point = float(sum(pts) / len(pts))
    lo, hi = pct_ci(sum(drs) / len(drs))
    return point, lo, hi


def diff_est(vals_a: dict, vals_b: dict, idx: dict, stratum: str):
    """Paired difference (a minus b); basic CI. Units: proportions."""
    pts, drs = [], []
    for g in GENS:
        if stratum == "E+N":
            pa = (2 / 3) * np.asarray(vals_a[(g, "E")], float).mean() + \
                (1 / 3) * np.asarray(vals_a[(g, "N")], float).mean()
            pb = (2 / 3) * np.asarray(vals_b[(g, "E")], float).mean() + \
                (1 / 3) * np.asarray(vals_b[(g, "N")], float).mean()
            da = (2 / 3) * draws_of(vals_a[(g, "E")], idx[(g, "E")]) + \
                (1 / 3) * draws_of(vals_a[(g, "N")], idx[(g, "N")])
            db = (2 / 3) * draws_of(vals_b[(g, "E")], idx[(g, "E")]) + \
                (1 / 3) * draws_of(vals_b[(g, "N")], idx[(g, "N")])
        else:
            va = np.asarray(vals_a[(g, stratum)], float)
            vb = np.asarray(vals_b[(g, stratum)], float)
            pa, pb = va.mean(), vb.mean()
            da = draws_of(va, idx[(g, stratum)])
            db = draws_of(vb, idx[(g, stratum)])
        pts.append(pa - pb)
        drs.append(da - db)
    point = float(sum(pts) / len(pts))
    lo, hi = basic_ci(point, sum(drs) / len(drs))
    return point, lo, hi
