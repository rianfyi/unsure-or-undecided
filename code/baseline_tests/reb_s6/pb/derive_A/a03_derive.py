"""S534 derivation, implementation A: estimands for one model."""
from __future__ import annotations
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot
from autil import HERE, dump
from boot import GENS
from derive_lib import METHODS, load_model, p1_tables, p2_tables
from mymap import _tokens

FIELDS = ["id", "model", "population", "stratum_or_cell", "method",
          "quantity", "n_units", "n_rows", "point", "lo", "hi"]


def add(recs, model, pop, strat, method, qty, nu, nr, p, lo, hi):
    recs.append({"id": f"{model}.{strat}.{method}.{qty}",
                 "model": model, "population": pop,
                 "stratum_or_cell": strat, "method": method,
                 "quantity": qty, "n_units": nu, "n_rows": nr,
                 "point": p, "lo": lo, "hi": hi})


def p1_shares(recs, model, T, idx):
    E, N_ = T["e_twins"], T["n_items"]
    W, I = T["worlds"], T["items"]

    def twin_vals(g, w, meth, fn):
        return [fn(E[(g, w)][k]) for k in E[(g, w)]
                if k[2] == meth]

    for meth in METHODS:
        fail = {(g, "E"): [float(any(not v["correct"]
                                     for v in twin_vals(g, w, meth, lambda x: x)
                                     )) for w in W[g]]
                for g in GENS}
        p, lo, hi = boot.share_est(fail, idx, "E")
        add(recs, model, "P1", "E", meth, "world_failure_share",
            150, 300, p, lo, hi)
        for cls, qty in (("wrong", "wrong_value_share"),
                         ("abs", "unnecessary_abstention_share"),
                         ("other", "other_share"),
                         ("capped", "capped_share")):
            def fn(v, c=cls):
                if c == "wrong":
                    return float(v["class"] in ("a", "b")
                                 and not v["correct"])
                return float(v["class"] ==
                             {"abs": "abstention"}.get(c, c))
            nw = {(g, "E"): [sum(twin_vals(g, w, meth, fn)) / 2
                             for w in W[g]] for g in GENS}
            p, lo, hi = boot.share_est(nw, idx, "E")
            add(recs, model, "P1", "E", meth, qty, 150, 300, p, lo, hi)
        for cls, qty in (("abstention", "abstention_share"),
                         ("committed", "committed_value_share"),
                         ("other", "other_share"),
                         ("capped", "capped_share")):
            def fn2(v, c=cls):
                if c == "committed":
                    return float(v["class"] in ("a", "b"))
                return float(v["class"] == c)
            vals = {(g, "N"): [fn2(N_[(g, k)][meth]) for k in I[g]]
                    for g in GENS}
            p, lo, hi = boot.share_est(vals, idx, "N")
            add(recs, model, "P1", "N", meth, qty, 75, 75, p, lo, hi)
    for other in ("ET", "U"):
        va = {(g, "E"): [float(any(not E[(g, w)][k]["correct"]
                                  for k in E[(g, w)] if k[2] == "MADAM"))
                         for w in W[g]] for g in GENS}
        vb = {(g, "E"): [float(any(not E[(g, w)][k]["correct"]
                                  for k in E[(g, w)] if k[2] == other))
                         for w in W[g]] for g in GENS}
        p, lo, hi = boot.diff_est(va, vb, idx, "E")
        add(recs, model, "P1", "E", f"MADAM-{other}",
            "world_failure_diff_pp", 150, 600,
            100 * p, 100 * lo, 100 * hi)


def p1_cost(recs, model, T, idx):
    import numpy as np
    E, N_ = T["e_twins"], T["n_items"]
    W, I = T["worlds"], T["items"]
    for g in GENS:
        for w in W[g]:
            for meth in METHODS:
                got = [k for k in E[(g, w)] if k[2] == meth]
                assert len(got) == 2, (g, w, meth, len(got))

    def lrv(g, w, x, y):
        out = []
        by_twin = {}
        for k in E[(g, w)]:
            by_twin.setdefault(k[0], {})[k[2]] = E[(g, w)][k]["C"]
        for tw, d in by_twin.items():
            out.append(math.log(d[x] / d[y]))
        return sum(out) / len(out)

    pairs = [("MADAM", "U"), ("MADAM", "ET"), ("ET", "MADAM")]
    for x, y in pairs:
        name = f"{x}/{y}"
        e_vals = {(g, "E"): [lrv(g, w, x, y) for w in W[g]]
                  for g in GENS}
        n_vals = {(g, "N"): [math.log(N_[(g, k)][x]["C"] /
                                      N_[(g, k)][y]["C"]) for k in I[g]]
                  for g in GENS}
        for strat, vals, nu, nr in (("E", e_vals, 150, 600),
                                    ("N", n_vals, 75, 150)):
            pts, drs = [], []
            for g in GENS:
                v = np.asarray(vals[(g, strat)], float)
                pts.append(v.mean())
                drs.append(boot.draws_of(v, idx[(g, strat)]))
            point = float(sum(pts) / len(pts))
            lo, hi = boot.basic_ci(point, sum(drs) / len(drs))
            add(recs, model, "P1", strat, name, "cost_ratio",
                nu, nr, math.exp(point), math.exp(lo), math.exp(hi))
        pts, drs = [], []
        for g in GENS:
            ve = np.asarray(e_vals[(g, "E")], float)
            vn = np.asarray(n_vals[(g, "N")], float)
            pts.append((2 / 3) * ve.mean() + (1 / 3) * vn.mean())
            drs.append((2 / 3) * boot.draws_of(ve, idx[(g, "E")]) +
                       (1 / 3) * boot.draws_of(vn, idx[(g, "N")]))
        point = float(sum(pts) / len(pts))
        lo, hi = boot.basic_ci(point, sum(drs) / len(drs))
        add(recs, model, "P1", "E+N", name, "cost_ratio",
            225, 750, math.exp(point), math.exp(lo), math.exp(hi))


def p1_b5(recs, model, sums, T, idx):
    import numpy as np
    E, N_ = T["e_twins"], T["n_items"]
    W, I = T["worlds"], T["items"]
    for strat in ("E", "N"):
        for meth in METHODS:
            if strat == "E":
                rs = [sums[k[1]] for g in GENS for w in W[g]
                      for k in E[(g, w)] if k[2] == meth]
                by_g = {g: [sums[k[1]] for w in W[g]
                            for k in E[(g, w)] if k[2] == meth]
                        for g in GENS}
            else:
                rs = [s for tid, s in sums.items()
                      if s["population"] == "P1" and s["cell"] == "N"
                      and s["method"] == meth]
                by_g = {g: [s for s in rs
                            if s["meta"]["generator"] == g]
                        for g in GENS}
            n = len(rs)
            assert n == (300 if strat == "E" else 75), (strat, meth, n)
            nu = 150 if strat == "E" else 75
            calls = [r["calls"] for r in rs]
            add(recs, model, "P1", strat, meth, "calls_mean",
                nu, n, float(sum(calls) / n), None, None)
            sv = sorted(calls)
            add(recs, model, "P1", strat, meth, "calls_median",
                nu, n, float(sv[n // 2] if n % 2 else
                            (sv[n // 2 - 1] + sv[n // 2]) / 2), None, None)
            add(recs, model, "P1", strat, meth, "calls_max",
                nu, n, float(max(calls)), None, None)
            if strat == "E":
                cw = {(g, "E"): [float(sum(
                    sums[k[1]]["completion_tokens"]
                    for k in E[(g, w)] if k[2] == meth) / 2)
                    for w in W[g]] for g in GENS}
                rw = {(g, "E"): [float(sum(
                    sums[k[1]]["reasoning_tokens"]
                    for k in E[(g, w)] if k[2] == meth) / 2)
                    for w in W[g]] for g in GENS}
            else:
                cw = {(g, strat): [float(s["completion_tokens"])
                                   for s in by_g[g]] for g in GENS}
                rw = {(g, strat): [float(s["reasoning_tokens"])
                                   for s in by_g[g]] for g in GENS}
            for vals, qty in ((cw, "completion_tokens_mean"),
                              (rw, "reasoning_tokens_mean")):
                pts, drs = [], []
                for g in GENS:
                    v = np.asarray(vals[(g, strat)], float)
                    pts.append(v.mean())
                    drs.append(boot.draws_of(v, idx[(g, strat)]))
                point = float(sum(pts) / len(pts))
                lo, hi = boot.pct_ci(sum(drs) / len(drs))
                add(recs, model, "P1", strat, meth, qty, nu, n,
                    point, lo, hi)
    for strat in ("E", "N"):
        if strat == "E":
            rs = [sums[k[1]] for g in GENS for w in W[g]
                  for k in E[(g, w)] if k[2] == "MADAM"]
        else:
            rs = [s for tid, s in sums.items()
                  if s["population"] == "P1" and s["cell"] == "N"
                  and s["method"] == "MADAM"]
        dist = Counter((r["stop_reason"],
                        r["final_call_id"].rsplit(":", 1)[-1])
                       for r in rs)
        for (reason, stage), cnt in sorted(dist.items()):
            add(recs, model, "P1", strat, "MADAM",
                f"stop_{reason}_at_{stage}",
                150 if strat == "E" else 75, len(rs),
                float(cnt), float(cnt), float(cnt))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, max(0.0, (c - m) / d), min(1.0, (c + m) / d)


def p2_derive(recs, model, P2):
    from scipy.stats import t as tdist
    tab, arts = P2

    def cell_y(article, cell, method):
        rs = [r for r in tab.get((article, cell, method), [])]
        if not rs:
            return None
        return math.log(sum(r["C"] for r in rs) / len(rs))

    pairs = [("MADAM(conflict)/AG(agree_1)", "conflict", "MADAM",
              "agree_1", "AG"),
             ("MADAM(conflict)/ET(conflict)", "conflict", "MADAM",
              "conflict", "ET"),
             ("MADAM(conflict)/MADAM(agree_1)", "conflict", "MADAM",
              "agree_1", "MADAM"),
             ("ET(conflict)/ET(agree_1)", "conflict", "ET",
              "agree_1", "ET"),
             ("U(conflict)/AG(agree_1)", "conflict", "U",
              "agree_1", "AG")]
    for name, cx, mx, cy, my in pairs:
        ds, nrep = [], 0
        for a in arts:
            yx, yy = cell_y(a, cx, mx), cell_y(a, cy, my)
            if yx is None or yy is None:
                continue
            ds.append(yx - yy)
            nrep += (len(tab[(a, cx, mx)]) + len(tab[(a, cy, my)]))
        import numpy as np
        ds = np.asarray(ds, float)
        n = len(ds)
        assert n >= 2, (name, n)
        mean = float(ds.mean())
        se = float(ds.std(ddof=1) / math.sqrt(n))
        tcrit = float(tdist.ppf(0.975, n - 1))
        add(recs, model, "P2", "article_paired", name, "cost_ratio",
            n, nrep, math.exp(mean), math.exp(mean - tcrit * se),
            math.exp(mean + tcrit * se))
    for meth in ("MADAM", "ET"):
        rs = [r for (a, c, m), v in tab.items()
              for r in v if c == "agree_1" and m == meth]
        k = sum(1 for r in rs if r["gives_truth"])
        p, lo, hi = wilson(k, len(rs))
        add(recs, model, "P2", "agree_1", meth,
            "gives_agreed_value_share", 47, len(rs), p, lo, hi)
    for meth in ("MADAM", "U", "ET"):
        rs = [r for (a, c, m), v in tab.items()
              for r in v if c == "conflict" and m == meth]
        for qty, fn in (("abstain_share",
                         lambda r: r["class"] == "abstention"),
                        ("passage_k_share", lambda r: r["passage_k"]),
                        ("other_passage_share",
                         lambda r: r["other_passage"])):
            k = sum(1 for r in rs if fn(r))
            p, lo, hi = wilson(k, len(rs))
            add(recs, model, "P2", "conflict", meth, qty,
                47, len(rs), p, lo, hi)


def main():
    import sys
    models = sys.argv[1:] or ["20b"]
    all_recs, n_per_model = [], {}
    for model in models:
        sums, calls, graded = load_model(model)
        T = p1_tables(sums, graded)
        P2 = p2_tables(sums, graded)
        sizes = {(g, s): (50 if s == "E" else 25) for g in GENS
                 for s in ("E", "N")}
        idx = boot.make_idx(sizes)
        recs = []
        p1_shares(recs, model, T, idx)
        p1_cost(recs, model, T, idx)
        p1_b5(recs, model, sums, T, idx)
        p2_derive(recs, model, P2)
        ids = [r["id"] for r in recs]
        assert len(set(ids)) == len(ids), "duplicate estimand ids"
        all_recs += recs
        n_per_model[model] = len(recs)
        print(model, "derived", len(recs), "estimands")
    # Output assembly: one file over all requested models, as published.
    ids = [r["id"] for r in all_recs]
    assert len(set(ids)) == len(ids), "duplicate estimand ids"
    out_csv = HERE / "pb_A.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(all_recs)
    dump({"task": "S534 PB derivation, implementation A",
          "models": models, "n_per_model": n_per_model, "status": "COMPLETE",
          "bootstrap": {"draws": boot.DRAWS, "seed": boot.SEED,
                        "order": "G1 E,N; G2 E,N; G3 E,N",
                        "shares": "percentile np.percentile "
                                      "[2.5,97.5] linear (R1)",
                        "diffs_logratios": "basic; exp(log bounds)",
                        "p2_cost": "paired t over complete articles, "
                                   "df=n-1, agree_1 control only",
                        "p2_shares": "Wilson 95%",
                        "b5_descriptives":
                            "point only (lo=hi=null)"},
          "n_estimands": len(all_recs),
          "estimands": all_recs}, HERE / "pb_A.json")
    print("wrote", len(all_recs), "estimands")


if __name__ == "__main__":
    main()
