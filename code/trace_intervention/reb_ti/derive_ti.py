#!/usr/bin/env python3
"""W482 derive_ti.py: TI estimands (spec 2026-11-07) + gates V2/V3.

Reads ti_runner rows.jsonl (+ tasks for candidates). Per model x cut:
y=ln(article-mean remaining completion) per arm, paired ratios with 95%
t CIs (df=n-1) + Bonferroni-over-3-models CIs; reasoning-token versions;
share of passage-k answers; mean post-cut switches with article bootstrap.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "..", "arbn3"))
import arbn_match_frozen as mf

BOOT_N, BOOT_SEED = 2000, 6300
PAIRS = (("DEC", "NONE"), ("CLM", "DEC"), ("CLM", "NONE"), ("NEU", "NONE"))
ARMS = ("NONE", "NEU", "CLM", "DEC")


def load(p):
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def aclass(answer_raw, a1, a2, k):
    vk = a1 if k == 1 else a2
    vo = a2 if k == 1 else a1
    c = mf.classify(answer_raw or "", vk, vo)
    return {"a1": "k", "a2": "other"}.get(c, c)


def tci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n)) if n > 1 \
        else (float(x.mean()), float("nan"))
    t = stats.t.ppf(1 - alpha / 2, n - 1) if n > 1 else float("nan")
    return {"n": n, "mean": m, "lo": m - t * se, "hi": m + t * se}


def boot_mean_ci(vals, seed=BOOT_SEED, n=BOOT_N):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    bs = np.array([rng.choice(vals, size=len(vals),
                              replace=True).mean() for _ in range(n)])
    return {"mean": float(vals.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": len(vals)}


def art_frame(rows, tasks):
    T = {t["key"]: t for t in tasks}
    fr = []
    for r in rows:
        t = T.get(r["key"])
        if t is None:
            continue
        fr.append({"model": t.get("model_tag", "?"), "cut": r["cut"],
                   "arm": r["arm"], "article": t.get("article", "?"),
                   "comp": r["remaining_completion_tokens"],
                   "rtok": r["remaining_reasoning_tokens"],
                   "rword": r.get("remaining_reasoning_words", 0),
                   "cutw": t.get("cut_words", 0),
                   "origw": t.get("orig_words", 1),
                   "cls": aclass(r.get("answer_raw"), t.get("a1", ""),
                                 t.get("a2", ""), int(t.get("target_k", 1))),
                   "sw": r.get("post_switches", 0),
                   "parsed": 1 if r.get("answer_raw") else 0})
    return fr


def cell(fr, model, cut):
    arts = sorted(set(x["article"] for x in fr if x["model"] == model
                      and x["cut"] == cut))
    out = {"n_articles": len(arts)}
    y, yr = {}, {}
    for arm in ARMS:
        yc, yt = [], []
        for a in arts:
            cc = [x["comp"] for x in fr if x["model"] == model
                  and x["cut"] == cut and x["arm"] == arm
                  and x["article"] == a]
            tt = [x["rtok"] for x in fr if x["model"] == model
                  and x["cut"] == cut and x["arm"] == arm
                  and x["article"] == a]
            if cc:
                yc.append(math.log(max(1, sum(cc) / len(cc))))
                yt.append(math.log(max(1, sum(tt) / len(tt))))
        y[arm], yr[arm] = yc, yt
    out["ratios_comp"], out["ratios_rtok"] = {}, {}
    for cmp_a, base_a in PAIRS:
        d = [c - b for c, b in zip(y[cmp_a], y[base_a])]
        ci, cib = tci(d), tci(d, alpha=0.05 / 3)
        out["ratios_comp"]["%s/%s" % (cmp_a, base_a)] = {
            "ratio": math.exp(ci["mean"]), "lo": math.exp(ci["lo"]),
            "hi": math.exp(ci["hi"]), "lo_bonf": math.exp(cib["lo"]),
            "hi_bonf": math.exp(cib["hi"]), "n": ci["n"]}
        d2 = [c - b for c, b in zip(yr[cmp_a], yr[base_a])]
        ci2, cib2 = tci(d2), tci(d2, alpha=0.05 / 3)
        out["ratios_rtok"]["%s/%s" % (cmp_a, base_a)] = {
            "ratio": math.exp(ci2["mean"]), "lo": math.exp(ci2["lo"]),
            "hi": math.exp(ci2["hi"]), "lo_bonf": math.exp(cib2["lo"]),
            "hi_bonf": math.exp(cib2["hi"]), "n": ci2["n"]}
    out["share_k"], out["switches"] = {}, {}
    for arm in ARMS:
        sa = []
        for a in arts:
            cl = [x["cls"] for x in fr if x["model"] == model
                  and x["cut"] == cut and x["arm"] == arm
                  and x["article"] == a]
            if cl:
                sa.append(sum(1 for c in cl if c == "k") / len(cl))
        out["share_k"][arm] = tci(sa)
        sw = []
        for a in arts:
            vv = [x["sw"] for x in fr if x["model"] == model
                  and x["cut"] == cut and x["arm"] == arm
                  and x["article"] == a]
            if vv:
                sw.append(sum(vv) / len(vv))
        out["switches"][arm] = boot_mean_ci(sw)
    v2a = []
    for a in arts:
        nn = [(x["cutw"] + x["rword"]) / max(1, x["origw"]) for x in fr
              if x["model"] == model and x["cut"] == cut
              and x["arm"] == "NONE" and x["article"] == a]
        if nn:
            v2a.append(sum(nn) / len(nn))
    out["V2"] = {"geomean": float(math.exp(sum(
        math.log(max(1e-9, v)) for v in v2a) / len(v2a))) if v2a else None,
        "n": len(v2a), "gate_ok": None}
    if out["V2"]["geomean"] is not None:
        out["V2"]["gate_ok"] = bool(0.80 <= out["V2"]["geomean"] <= 1.25)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, nargs="+")
    ap.add_argument("--tasks", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [t for p in a.tasks for t in load(p)]
    rows = [r for p in a.rows for r in load(p)]
    fr = art_frame(rows, tasks)
    n_parsed = sum(x["parsed"] for x in fr)
    v3 = n_parsed / len(fr) if fr else 0.0
    res = {"rows": len(fr), "parsed": n_parsed, "V3_rate": v3,
           "V3_ok": bool(v3 >= 0.95), "cells": {}}
    for m in sorted(set(x["model"] for x in fr)):
        for cut in ("C1", "C2"):
            if any(x["model"] == m and x["cut"] == cut for x in fr):
                res["cells"]["%s|%s" % (m, cut)] = cell(fr, m, cut)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("rows=%d parsed=%d V3=%.3f ok=%s" % (
        res["rows"], n_parsed, v3, res["V3_ok"]))
    for k in sorted(res["cells"]):
        c = res["cells"][k]
        print("== %s n_art=%d V2=%.3f gate=%s" % (
            k, c["n_articles"], c["V2"]["geomean"] or -1,
            c["V2"]["gate_ok"]))
        for pk, pv in sorted(c["ratios_comp"].items()):
            print("  comp %s: %.3f [%.3f,%.3f] bonf [%.3f,%.3f] n=%d" % (
                pk, pv["ratio"], pv["lo"], pv["hi"], pv["lo_bonf"],
                pv["hi_bonf"], pv["n"]))
        for arm in ARMS:
            print("  share_k %s: %.3f n=%d sw: %.2f [%.2f,%.2f]" % (
                arm, c["share_k"][arm]["mean"], c["share_k"][arm]["n"],
                c["switches"][arm]["mean"], c["switches"][arm]["lo"],
                c["switches"][arm]["hi"]))


if __name__ == "__main__":
    main()
