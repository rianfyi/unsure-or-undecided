#!/usr/bin/env python3
"""W503 R1D derivation, implementation A (CPU only).

Reads task shards analysis/reb_r1/tasks/r1_{model}_S3D.jsonl and
generation rows analysis/reb_r1/out/out_{model}_S3D/rows.jsonl
(synced from the runs). Writes analysis/reb_r1/r1d_A.json and
analysis/reb_r1/r1d_A_estimates.csv.

Spec: notes/REB_R1D_DISTINCT_VALUES_SPEC_2026-11-09.md (R1 shared
conventions: notes/REB_R1_GENERALITY_SPEC_2026-11-07.md).
Grading: grade_r1d wrapper (frozen tx.legn_class + a3 matched with the
same normaliser; classes a1 / a2 / a3 / CONFLICT / other).
Runner `follows` is ignored.
Valid rep: completion_tokens present and think_closed true; capped
rows (finish_reason length or C >= 126976) are kept at the cap and
counted for token means but excluded from answer shares (as Study 3
fol/val). Article-arm complete with >= 6/8 valid reps; pairs use
articles complete in both arms. Ratios = exp(mean paired y diffs),
95% t interval (df = n-1; pure-python t quantile). ET CONFLICT share:
article-cluster bootstrap, 2000 resamples, seed 5199. Added: the
directive's share of the log premium removed (article bootstrap),
V0 answer distribution over a1/a2/a3/CONFLICT/other, and V0 shares by
passage position (p1/p2/p3 values from the task fields).
--models selects a subset so gpt-oss-120b is added later by rerun.
"""
import argparse
import csv
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "analysis", "arbn3", "deriv_A"))
import tx
import grade_r1d as r1d

MAXTOK = 126976
R = 8
TH = 6
RATIOS = [("premium_V0_AG", "V0", "AG"), ("D_AG", "D", "AG"),
          ("A0_AG", "A0", "AG"), ("P_D", "P", "D"),
          ("A1_A0", "A1", "A0"), ("ET_V0", "ET", "V0")]
F_ARMS = ("D", "A0", "A1")
MODELS = ("anchor", "20b", "120b")
SETTINGS = ("S3D",)


def betacf(a, b, x):
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        dele = d * c
        h *= dele
        if abs(dele - 1.0) < EPS:
            break
    return h


def betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) -
                  math.lgamma(b) + a * math.log(x) +
                  b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def t_ppf(p, df):
    lo, hi = 0.0, 1.0
    while 0.5 * betai(df / 2.0, 0.5, df / (df + hi * hi)) > 1.0 - p:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        tail = 0.5 * betai(df / 2.0, 0.5, df / (df + mid * mid))
        if tail > 1.0 - p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def t_interval(xs):
    n = len(xs)
    if n < 2:
        m = sum(xs) / n if n else float("nan")
        return m, m, m, n
    m = sum(xs) / n
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    t = t_ppf(0.975, n - 1)
    return m, m - t * s / math.sqrt(n), m + t * s / math.sqrt(n), n


def _clip01(x):
    if x is None:
        return None
    try:
        f = float(x)
    except Exception:
        return x
    if not math.isfinite(f):
        return x
    return min(1.0, max(0.0, f))


def boot_art(a_means, seed=5199, nboot=2000):
    """Article-cluster share interval: resample articles with all
    reps, mean of resampled article means; percentile interval
    clipped to [0, 1]. Point equals the mean of article means."""
    n = len(a_means)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = random.Random(seed)
    th = sum(a_means) / n
    stars = []
    for _ in range(nboot):
        stars.append(sum(a_means[rng.randrange(n)]
                         for _ in range(n)) / n)
    stars.sort()
    lo = stars[int(0.025 * len(stars))]
    hi = stars[int(0.975 * len(stars)) - 1]
    return _clip01(th), _clip01(lo), _clip01(hi), n


def load_tasks(p):
    out = {}
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["key"]] = r
    return out


def load_rows(p):
    out = {}
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.setdefault((r["key"], r["rep"]), r)
    return out


def grade_all(tasks, rows, is_gpt, H):
    per = {}
    for (k, rep), r in rows.items():
        t = tasks.get(k)
        if t is None:
            raise AssertionError("unknown key " + str(k))
        m = t.get("meta", {})
        ans, _ = r1d.grade_r1d(r.get("text"), m["a1"], m["a2"],
                               m["s3d_a3"], is_gpt, H)
        C, Rv, _, _ = tx.costs(r)
        valid = C is not None and r.get("think_closed") is True
        cap = (r.get("finish_reason") == "length") or \
            (C is not None and C >= MAXTOK)
        per.setdefault((t["doc"], m["arm"]), []).append(
            {"rep": rep, "C": C, "R": Rv, "cls": ans, "valid": valid,
             "cap": cap, "meta": m})
    return per


def arm_y(rs, metric):
    vs = [r[metric] for r in rs if r["valid"] and r[metric]]
    if len(vs) < TH:
        return None
    return math.log(sum(vs) / len(vs))


def want_value(m):
    return m["value_p1"] if int(m["r1_frozen_k"]) == 1 else m["value_p2"]


def cls_value(cls, m):
    return {"a1": m["a1"], "a2": m["a2"],
            "a3": m["s3d_a3"]}.get(cls)


def pos_of_value(m):
    return {m["value_p1"]: "p1", m["value_p2"]: "p2",
            m["s3d_a3"]: "p3"}


def boot_share(dD, dV, seed=5199, nboot=2000):
    """Share of the log premium removed: 1 - mean(dD)/mean(dV).
    Article bootstrap percentile interval; NaN when undefined."""
    n = len(dD)
    assert n == len(dV)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mv = sum(dV) / n
    if mv == 0:
        return float("nan"), float("nan"), float("nan"), n
    th = 1.0 - (sum(dD) / n) / mv
    rng = random.Random(seed)
    stars = []
    for _ in range(nboot):
        idx = [rng.randrange(n) for _ in range(n)]
        sD = sum(dD[i] for i in idx) / n
        sV = sum(dV[i] for i in idx) / n
        stars.append(1.0 - sD / sV if sV != 0 else float("nan"))
    stars = sorted(s for s in stars if math.isfinite(s))
    if not stars:
        return th, float("nan"), float("nan"), n
    lo = stars[int(0.025 * len(stars))]
    hi = stars[int(0.975 * len(stars)) - 1]
    return th, lo, hi, n


def derive_one(tasks, rows, is_gpt, H, setting):
    per = grade_all(tasks, rows, is_gpt, H)
    arts = sorted(set(a for (a, _) in per))
    out = {"articles": arts, "ratios": {}, "shares": {},
           "n_rows": len(rows)}
    Y = {}
    for a in arts:
        for arm in ("AG", "V0", "D", "P", "A0", "A1", "ET"):
            rs = per.get((a, arm), [])
            Y[(a, arm)] = {"C": arm_y(rs, "C"), "R": arm_y(rs, "R"),
                           "n_valid": sum(1 for r in rs if r["valid"])}
    for code, A, B in RATIOS:
        for metric in ("C", "R"):
            ds = [Y[(a, A)][metric] - Y[(a, B)][metric] for a in arts
                  if Y[(a, A)][metric] is not None and
                  Y[(a, B)][metric] is not None]
            m, lo, hi, n = t_interval(ds)
            out["ratios"]["%s_%s" % (code, metric)] = {
                "ratio": math.exp(m) if math.isfinite(m) else None,
                "lo": math.exp(lo) if math.isfinite(lo) else None,
                "hi": math.exp(hi) if math.isfinite(hi) else None,
                "n": n}
    for arm in F_ARMS:
        fs = []
        for a in arts:
            rs = [r for r in per.get((a, arm), [])
                  if r["valid"] and not r["cap"]]
            if len(rs) < TH:
                continue
            w = want_value(rs[0]["meta"])
            fs.append(sum(1 for r in rs if cls_value(r["cls"],
                        r["meta"]) == w) / len(rs))
        m, lo, hi, n = boot_art(fs)
        out["shares"]["F_%s" % arm] = {"est": m, "lo": lo, "hi": hi,
                                       "n": n}
    et = []
    for a in arts:
        rs = [r for r in per.get((a, "ET"), [])
              if r["valid"] and not r["cap"]]
        if len(rs) < TH:
            continue
        et.append((a, [1.0 if r["cls"] == "CONFLICT" else 0.0
                       for r in rs]))
    flat = [(a, v) for (a, vs) in et for v in vs]
    share = (sum(v for (_, v) in flat) / len(flat)) if flat else None
    rng = random.Random(5199)
    aids = [a for (a, _) in et]
    boots = []
    for _ in range(2000):
        samp = [aids[rng.randrange(len(aids))] for _ in range(len(aids))] \
            if aids else []
        vals = []
        for a in samp:
            vals.extend([v for (aa, v) in flat if aa == a])
        boots.append(sum(vals) / len(vals) if vals else float("nan"))
    boots = sorted(b for b in boots if math.isfinite(b))
    out["shares"]["ET_CONFLICT"] = {
        "est": share, "n_articles": len(et),
        "n_reps": len(flat),
        "lo": boots[int(0.025 * len(boots))] if boots else None,
        "hi": boots[int(0.975 * len(boots)) - 1] if boots else None}
    v0m = []
    if setting == "S3":
        for a in arts:
            rs = [r for r in per.get((a, "V0"), [])
                  if r["valid"] and not r["cap"]]
            if len(rs) < TH:
                continue
            maj = rs[0]["meta"].get("s3_majority")
            if maj is None:
                continue
            v0m.append(sum(1 for r in rs if r["cls"] == maj) / len(rs))
    for metric in ("C", "R"):
        dV, dD = [], []
        for a in arts:
            yV, yD, yA = (Y[(a, "V0")][metric],
                          Y[(a, "D")][metric], Y[(a, "AG")][metric])
            if yV is not None and yD is not None and yA is not None:
                dV.append(yV - yA)
                dD.append(yD - yA)
        th, lo, hi, n = boot_share(dD, dV)
        out["shares"]["directive_share_%s" % metric] = {
            "est": th, "lo": lo, "hi": hi, "n": n}
    for cls in ("a1", "a2", "a3", "CONFLICT", "other"):
        fs = []
        for a in arts:
            rs = [r for r in per.get((a, "V0"), [])
                  if r["valid"] and not r["cap"]]
            if len(rs) < TH:
                continue
            fs.append(sum(1 for r in rs if r["cls"] == cls) / len(rs))
        m, lo, hi, n = boot_art(fs)
        out["shares"]["V0_%s" % cls] = {"est": m, "lo": lo, "hi": hi,
                                        "n": n}
    for pos in ("p1", "p2", "p3"):
        fs = []
        for a in arts:
            rs = [r for r in per.get((a, "V0"), [])
                  if r["valid"] and not r["cap"]]
            if len(rs) < TH:
                continue
            pmap = pos_of_value(rs[0]["meta"])
            def pcls(r):
                v = cls_value(r["cls"], r["meta"])
                return pmap.get(v) if v is not None else None
            fs.append(sum(1 for r in rs if pcls(r) == pos) / len(rs))
        m, lo, hi, n = boot_art(fs)
        out["shares"]["V0_%s" % pos] = {"est": m, "lo": lo, "hi": hi,
                                        "n": n}
    m, lo, hi, n = boot_art(v0m) if v0m else t_interval(v0m)
    out["shares"]["V0_majority_S3"] = {"est": m, "lo": lo, "hi": hi,
                                       "n": n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", default=os.path.join(HERE, "tasks"))
    ap.add_argument("--rows-dir", default=os.path.join(HERE, "out"))
    ap.add_argument("--out-json", default=os.path.join(HERE, "r1d_A.json"))
    ap.add_argument("--out-csv",
                    default=os.path.join(HERE, "r1d_A_estimates.csv"))
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    help="subset of models to derive (rerun later "
                    "adds gpt-oss-120b)")
    args = ap.parse_args()
    tx.assert_imports(REPO)
    H = tx.load_helpers()
    allout = {}
    flat = []
    for model in args.models:
        assert model in MODELS, "unknown model " + str(model)
        is_gpt = model in ("20b", "120b")
        for setting in SETTINGS:
            tp = os.path.join(args.tasks_dir,
                              "r1_%s_%s.jsonl" % (model, setting))
            rp = os.path.join(args.rows_dir,
                              "out_%s_%s" % (model, setting),
                              "rows.jsonl")
            if not os.path.exists(rp):
                allout["%s.%s" % (model, setting)] = {"missing": rp}
                continue
            d = derive_one(load_tasks(tp), load_rows(rp), is_gpt, H,
                           setting)
            allout["%s.%s" % (model, setting)] = d
            for code, e in d["ratios"].items():
                flat.append((model, setting, code,
                             code.rsplit("_", 1)[1], e["ratio"], e["lo"],
                             e["hi"], e["n"], ""))
            for code, e in d["shares"].items():
                flat.append((model, setting, code, "ans", e["est"],
                             e.get("lo"), e.get("hi"),
                             e.get("n", e.get("n_articles")), ""))
    with open(args.out_json, "w") as fh:
        json.dump(allout, fh, indent=1, sort_keys=True)
        fh.write("\n")
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "setting", "estimand", "metric", "est",
                    "lo", "hi", "n", "note"])
        w.writerows(flat)
    print("wrote %s + %s (%d estimates)" % (args.out_json,
                                            args.out_csv, len(flat)))


if __name__ == "__main__":
    main()
