#!/usr/bin/env python3
"""S563 XFAM Part A DERIVE, implementation A.

Self-consistency abstinence baseline (SC3/SC4/SC5) against the stopping
rule (ET-3) and one unresolved call, per binding spec
notes/S563_XFAM_PARTA_DERIVE_BRIEF_2026-11-12.md
(SHA-256 3606b875a8089a3b08aa62f9655a896489938f2780cb41cb1f94cc7c2b8faab).
Follows analysis/reb_s7/regrade_B/t_transfer.py for the stored
comparators (re-scored with x3, as S545). Imports only shared helpers
from analysis/reb_s7/regrade_B/blib.py (qd_class, is_capped, costs,
prep_row, boot). CPU only. Writes only under
analysis/reb_s8/xfam/derive_partA_A/.

Usage: rtk python3 analysis/reb_s8/xfam/derive_partA_A/derive_A.py
  [--models 20b]  (default: every m with out_<m>_A/rows.jsonl present)
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/path/to/repo"
sys.path.insert(0, os.path.join(ROOT, "analysis/reb_s7/regrade_B"))
import blib as B  # noqa: E402  shared frozen grading + bootstrap

SPEC_SHA = "3606b875a8089a3b08aa62f9655a896489938f2780cb41cb1f94cc7c2b8faab"
SEED = 563001  # implementation A bootstrap seed (stated)
BOOT_B = 10000
CAP = 126976
XFAM = os.path.join(ROOT, "analysis/reb_s8/xfam")
XRUN = os.path.join(ROOT, "analysis/reb_r2/xrun")
LEGS = {"anchor": ("legs_qwen", False), "20b": ("legs_20b", True),
        "120b": ("legs_120b", True)}
# v32 Table 14 regraded values the comparators must reproduce (spec).
# R2 adds settleable ET3/U: 1.36 / 1.36 / 1.35.
EXPECTED = {
    "anchor": {"fail_u": 0.0, "fail_et3": 0.0, "uns": 0.12,
               "set": 1.36, "pstar": 0.041},
    "20b": {"fail_u": 0.7, "fail_et3": 7.5, "uns": 0.54,
            "set": 1.36, "pstar": 0.129},
    "120b": {"fail_u": 0.3, "fail_et3": 6.7, "uns": 0.41,
             "set": 1.35, "pstar": 0.102},
}


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def exp_side(cands, gold):
    if gold == str(cands.get("a")):
        return "a"
    if gold == str(cands.get("b")):
        return "b"
    return None


def gmean_gen(vg):
    return float(np.mean([float(np.mean(v)) for v in vg.values() if len(v)]))


def ci_basic(vg):
    th = gmean_gen(vg)
    o, _ = B.boot(th, vg, 1, 0, 50, SEED, BOOT_B, "c")
    return th, o["lb"], o["ub"]


def ci_pct(vg):
    th = gmean_gen(vg)
    o, _ = B.boot(th, vg, -1, 0, 50, SEED, BOOT_B, "q")
    return th, o["lo"], o["hi"]


def grade_partA(model):
    """Grade the 5 samples of every Part A item. Returns items dict."""
    _, is_gpt = LEGS[model]
    rows = load_jsonl(os.path.join(XFAM, "out_%s_A" % model, "rows.jsonl"))
    items, class_counts, ncap, nmiss = {}, {}, 0, 0
    for r in rows:
        meta = r.get("meta") or {}
        cands = meta.get("candidates") or {}
        cls, _ = B.qd_class(r.get("text"), cands, is_gpt, True)
        cap = B.is_capped(r, CAP)
        C, R, _, _ = B.costs(r)
        class_counts[cls] = class_counts.get(cls, 0) + 1
        ncap += int(bool(cap))
        if C is None:
            nmiss += 1
            continue
        key = r.get("key")
        it = items.setdefault(key, {"samples": [], "g": meta.get("generator"),
                                    "s": meta.get("stratum"), "doc": r.get("doc"),
                                    "twin": meta.get("twin"),
                                    "exp": exp_side(cands, r.get("gold"))})
        it["samples"].append({"cls": cls, "cap": cap, "C": C, "R": R,
                                   "rep": r.get("rep")})
    return rows, items, class_counts, ncap, nmiss


def sc_answer(samples, k):
    votes = {}
    for s in samples:
        if not s["cap"] and s["cls"] in ("a", "b"):
            votes[s["cls"]] = votes.get(s["cls"], 0) + 1
    if not votes:
        return "CONFLICT"
    best = max(votes, key=lambda c: votes[c])
    return best if votes[best] >= k else "CONFLICT"


def partA_stats(items):
    """Per-item SC answers/costs and sample-0 single-call values."""
    out = {}
    for key, it in items.items():
        it["samples"] = sorted(it["samples"], key=lambda s: s["rep"])
        ans = {k: sc_answer(it["samples"], k) for k in (3, 4, 5)}
        s0 = it["samples"][0]
        assert s0["rep"] == 0, key
        d = dict(it)
        d["cost"] = sum(s["C"] for s in it["samples"])
        d["costR"] = sum(s["R"] for s in it["samples"])
        d["ans"] = ans
        d["s0_cls"] = s0["cls"]
        d["s0_cap"] = s0["cap"]
        d["s0_C"] = s0["C"]
        d["s0_R"] = s0["R"]
        out[key] = d
    return out


def load_legs(model):
    """Mirror t_transfer.load_xrun: E/N dicts keyed (G, doc, arm)."""
    fname, _ = LEGS[model]
    E, N, n = {}, {}, 0
    for line in open(os.path.join(XRUN, "%s.jsonl" % fname)):
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        G, s, arm = str(r.get("cond", "")).split(".")
        if arm not in ("U", "ET-3"):
            continue
        (E if s == "E" else N).setdefault((G, str(r.get("doc")), arm), []).append(r)
    return E, N, n


def comp_stats(model):
    """Stored comparators re-scored with x3 (S545). Rep-mean per unit."""
    _, is_gpt = LEGS[model]
    E, N, n = load_legs(model)
    Ew, Nw, nmiss = {}, {}, 0
    for (G, w, arm), rs in E.items():
        for r in rs:
            q = B.prep_row(r, True, CAP, is_gpt)
            if q is None:
                nmiss += 1
                continue
            Ew.setdefault((G, w, q["twin"]), {}).setdefault(arm, []).append(q)
    for (G, w, arm), rs in N.items():
        for r in rs:
            q = B.prep_row(r, True, CAP, is_gpt)
            if q is None:
                nmiss += 1
                continue
            Nw.setdefault((G, w), {}).setdefault(arm, []).append(q)
    S = {}
    for arm in ("U", "ET-3"):
        worlds = {}
        for (G, w, tw), d in Ew.items():
            if arm in d:
                worlds.setdefault((G, w), {})[tw] = d[arm]
        items = {k: d[arm] for k, d in Nw.items() if arm in d}
        S[arm] = {"worlds": worlds, "items": items}
    return S, n, nmiss


def cost_of(rs, key="C"):
    reps = sorted(set(r.get("rep", 0) for r in rs))
    out = []
    for rp in reps:
        q = [r[key] if r[key] is not None else r["C"] for r in rs
             if r.get("rep", 0) == rp]
        out.append(float(np.mean([max(1, v) for v in q])))
    return float(np.mean(out))


def vg_of(pairs):
    vg = vg_new()
    for g, v in pairs:
        vg[g].append(v)
    return vg


def build_vg_sc(st):
    """vg dicts per SC k and sample-0 from Part A items."""
    worlds, nitems = {}, {}
    for key, d in st.items():
        if d["s"] == "E":
            worlds.setdefault((d["g"], d["doc"]), {})[d["twin"]] = d
        elif d["s"] == "N":
            nitems[(d["g"], d["doc"])] = d
    V = {}
    for k in (3, 4, 5):
        F, H, TE, TN, TR, NR = [], [], [], [], [], []
        for (g, w) in sorted(worlds):
            tw = worlds[(g, w)]
            t1, t2 = tw[1], tw[2]
            f = 1.0 if (t1["ans"][k] != t1["exp"] or
                        t2["ans"][k] != t2["exp"]) else 0.0
            F.append((g, f))
            TE.append((g, (t1["cost"] + t2["cost"]) / 2))
            TR.append((g, (t1["costR"] + t2["costR"]) / 2))
        for (g, d) in sorted(nitems):
            it = nitems[(g, d)]
            H.append((g, 1.0 if it["ans"][k] == "CONFLICT" else 0.0))
            TN.append((g, float(it["cost"])))
            NR.append((g, float(it["costR"])))
        V[k] = {"F": vg_of(F), "H": vg_of(H), "TE": vg_of(TE),
                "TN": vg_of(TN), "TR": vg_of(TR), "NR": vg_of(NR)}
    F0, H0, TE0, TN0, TR0, NR0 = [], [], [], [], [], []
    for (g, w) in sorted(worlds):
        tw = worlds[(g, w)]
        t1, t2 = tw[1], tw[2]
        f = 1.0 if ((t1["s0_cap"] or t1["s0_cls"] != t1["exp"]) or
                    (t2["s0_cap"] or t2["s0_cls"] != t2["exp"])) else 0.0
        F0.append((g, f))
        TE0.append((g, (t1["s0_C"] + t2["s0_C"]) / 2))
        TR0.append((g, (t1["s0_R"] + t2["s0_R"]) / 2))
    for (g, d) in sorted(nitems):
        it = nitems[(g, d)]
        H0.append((g, 1.0 if it["s0_cls"] == "CONFLICT" else 0.0))
        TN0.append((g, float(it["s0_C"])))
        NR0.append((g, float(it["s0_R"])))
    V[0] = {"F": vg_of(F0), "H": vg_of(H0), "TE": vg_of(TE0),
            "TN": vg_of(TN0), "TR": vg_of(TR0), "NR": vg_of(NR0)}
    return V, worlds, nitems


def build_vg_comp(S):
    """vg dicts for stored U / ET-3 arms (rep-mean per unit)."""
    V = {}
    for arm in ("U", "ET-3"):
        F, H, TE, TN, TR, NR = [], [], [], [], [], []
        for (g, w) in sorted(S[arm]["worlds"]):
            tw = S[arm]["worlds"][(g, w)]
            rs = tw[1] + tw[2]
            F.append((g, fail_of(rs)))
            TE.append((g, cost_of(rs, "C")))
            TR.append((g, cost_of(rs, "R")))
        for (g, w) in sorted(S[arm]["items"]):
            rs = S[arm]["items"][(g, w)]
            H.append((g, conf_of(rs)))
            TN.append((g, cost_of(rs, "C")))
            NR.append((g, cost_of(rs, "R")))
        V[arm] = {"F": vg_of(F), "H": vg_of(H), "TE": vg_of(TE),
                  "TN": vg_of(TN), "TR": vg_of(TR), "NR": vg_of(NR)}
    return V


def diff_vg(A, B):
    out = {}
    for g in ("G1", "G2", "G3"):
        assert len(A[g]) == len(B[g]), g
        out[g] = [a - b for a, b in zip(A[g], B[g])]
    return out


def rep_costs(rs, key):
    d = {}
    for rp in sorted(set(r.get("rep", 0) for r in rs)):
        q = [r[key] if r[key] is not None else r["C"] for r in rs
             if r.get("rep", 0) == rp]
        d[rp] = float(np.mean([max(1, v) for v in q]))
    return d


def comp_ln_N(S, a, b):
    """Table-14 N log-ratio: mean over reps of per-rep log diffs."""
    vg = vg_new()
    for (g, w) in sorted(S[a]["items"]):
        if (g, w) not in S[b]["items"]:
            continue
        ca = rep_costs(S[a]["items"][(g, w)], "C")
        cb = rep_costs(S[b]["items"][(g, w)], "C")
        vals = [math.log(ca[r]) - math.log(cb[r]) for r in ca if r in cb]
        if vals:
            vg[g].append(float(np.mean(vals)))
    return vg


def comp_ln_E(S, a, b):
    """Table-14 E log-ratio: mean over reps of per-rep world log diffs."""
    vg = vg_new()
    for (g, w) in sorted(S[a]["worlds"]):
        if (g, w) not in S[b]["worlds"]:
            continue
        ta, tb = S[a]["worlds"][(g, w)], S[b]["worlds"][(g, w)]
        reps = sorted(set([r.get("rep", 0) for r in
                           ta[1] + ta[2] + tb[1] + tb[2]]))
        vals = []
        for rp in reps:
            a1 = [r["C"] for r in ta[1] if r.get("rep", 0) == rp]
            a2 = [r["C"] for r in ta[2] if r.get("rep", 0) == rp]
            b1 = [r["C"] for r in tb[1] if r.get("rep", 0) == rp]
            b2 = [r["C"] for r in tb[2] if r.get("rep", 0) == rp]
            if a1 and a2 and b1 and b2:
                mx = (math.log(np.mean(a1)) + math.log(np.mean(a2))) / 2
                mu = (math.log(np.mean(b1)) + math.log(np.mean(b2))) / 2
                vals.append(mx - mu)
        if vals:
            vg[g].append(float(np.mean(vals)))
    return vg


def sc_ln_N(nitems, comp_items):
    """R2 N log-ratio: SC ln(sum) minus comparator mean-rep ln."""
    vg = vg_new()
    for (g, w) in sorted(nitems):
        if (g, w) not in comp_items:
            continue
        sc_log = math.log(max(1, float(nitems[(g, w)]["cost"])))
        ca = rep_costs(comp_items[(g, w)], "C")
        clog = float(np.mean([math.log(v) for v in ca.values()]))
        vg[g].append(sc_log - clog)
    return vg


def sc_ln_E(worlds, comp_worlds):
    """R2 E log-ratio: mean-twin SC ln minus mean-rep mean-twin comp ln."""
    vg = vg_new()
    for (g, w) in sorted(worlds):
        if (g, w) not in comp_worlds:
            continue
        t1, t2 = worlds[(g, w)][1], worlds[(g, w)][2]
        sc_log = (math.log(max(1, float(t1["cost"]))) +
                  math.log(max(1, float(t2["cost"])))) / 2
        cw = comp_worlds[(g, w)]
        reps = sorted(set(r.get("rep", 0) for r in cw[1] + cw[2]))
        per = []
        for rp in reps:
            b1 = [r["C"] for r in cw[1] if r.get("rep", 0) == rp]
            b2 = [r["C"] for r in cw[2] if r.get("rep", 0) == rp]
            if b1 and b2:
                m1 = math.log(float(np.mean([max(1, v) for v in b1])))
                m2 = math.log(float(np.mean([max(1, v) for v in b2])))
                per.append((m1 + m2) / 2.0)
        if per:
            vg[g].append(sc_log - float(np.mean(per)))
    return vg


def logdiff_vg(A, B):
    out = {}
    for g in ("G1", "G2", "G3"):
        assert len(A[g]) == len(B[g]), g
        out[g] = [math.log(max(1, a)) - math.log(max(1, b))
                  for a, b in zip(A[g], B[g])]
    return out


def R(model, method, est, estv, lo, hi, n):
    return {"model": model, "method": method, "estimand": est, "est": estv,
            "lo": lo, "hi": hi, "n": n}


def base_rows(model, method, V):
    th, lo, hi = ci_pct(V["F"])
    out = [R(model, method, "FAIL", 100 * th, 100 * lo, 100 * hi, 300)]
    th, lo, hi = ci_pct(V["H"])
    out.append(R(model, method, "h", 100 * th, 100 * lo, 100 * hi, 150))
    for key, col in (("tE", "TE"), ("tN", "TN"), ("tE_R", "TR"), ("tN_R", "NR")):
        th, lo, hi = ci_pct(V[col])
        out.append(R(model, method, key, th, lo, hi,
                     300 if col in ("TE", "TR") else 150))
    return out


def contrast_rows(model, mA, VA, mB, VB, lnN=None, lnE=None, labels=None):
    suf = "_vs_" + ("U" if mB == "U" else "ET3")
    out = []
    th, lb, ub = ci_basic(diff_vg(VA["F"], VB["F"]))
    out.append(R(model, mA, "dFAIL" + suf, 100 * th, 100 * lb, 100 * ub, 300))
    th, lb, ub = ci_basic(diff_vg(VA["H"], VB["H"]))
    out.append(R(model, mA, "dh" + suf, 100 * th, 100 * lb, 100 * ub, 150))
    th, lb, ub = ci_basic(lnN if lnN is not None
                          else logdiff_vg(VA["TN"], VB["TN"]))
    out.append(R(model, mA, "UNS" + suf, math.exp(th), math.exp(lb),
                   math.exp(ub), 150))
    th, lb, ub = ci_basic(lnE if lnE is not None
                          else logdiff_vg(VA["TE"], VB["TE"]))
    out.append(R(model, mA, "SET" + suf, math.exp(th), math.exp(lb),
                   math.exp(ub), 300))
    mEa, mEb = gmean_gen(VA["TE"]), gmean_gen(VB["TE"])
    mNa, mNb = gmean_gen(VA["TN"]), gmean_gen(VB["TN"])
    pv, plab = pstar_of(mEa, mEb, mNa, mNb)
    if labels is not None:
        labels[mA + ":PSTAR" + suf] = plab
    lo, hi, nanf = paired_boot(VA["TE"], VB["TE"], VA["TN"], VB["TN"],
                               lambda a, b, c, d: pstar_of(a, b, c, d))
    out.append(R(model, mA, "PSTAR" + suf,
                   plab if pv is None else pv,
                   None if pv is None else lo, None if pv is None else hi,
                   450))
    eA, eB = gmean_gen(VA["F"]), gmean_gen(VB["F"])
    hA, hB = gmean_gen(VA["H"]), gmean_gen(VB["H"])
    pv, plab = pacc_of(eA, eB, hA, hB)
    if labels is not None:
        labels[mA + ":PACC" + suf] = plab
    lo, hi, nanf = paired_boot(VA["F"], VB["F"], VA["H"], VB["H"],
                               lambda a, b, c, d: (pacc_of(a, b, c, d)[0],
                                                   pacc_of(a, b, c, d)[1]))
    out.append(R(model, mA, "PACC" + suf,
                   plab if pv is None else pv,
                   None if pv is None else lo, None if pv is None else hi,
                   450))
    return out


def derive_model(model):
    rows, items, class_counts, ncap, nmiss = grade_partA(model)
    st = partA_stats(items)
    V, worlds, nitems = build_vg_sc(st)
    assert len(items) == 750, len(items)
    assert len(worlds) == 300 and len(nitems) == 150
    assert all(len(v) == 5 for v in
               [d["samples"] for d in st.values()]), "samples/item"
    S, nlegs, nmiss_legs = comp_stats(model)
    VC = build_vg_comp(S)
    assert len(VC["U"]["F"]["G1"]) + len(VC["U"]["F"]["G2"]) + \
        len(VC["U"]["F"]["G3"]) == 300
    assert len(VC["U"]["H"]["G1"]) + len(VC["U"]["H"]["G2"]) + \
        len(VC["U"]["H"]["G3"]) == 150
    for arm in ("U", "ET-3"):
        for k in ("F", "H", "TE", "TN"):
            for g in ("G1", "G2", "G3"):
                a, b = V[4][k][g], VC[arm][k][g]
                assert len(a) == len(b), (arm, k, g)
    out, labels = [], {}
    out += base_rows(model, "U", VC["U"])
    out += base_rows(model, "ET3", VC["ET-3"])
    out += contrast_rows(model, "ET3", VC["ET-3"], "U", VC["U"],
                         comp_ln_N(S, "ET-3", "U"), comp_ln_E(S, "ET-3", "U"),
                         labels)
    for k, m in ((3, "SC3"), (4, "SC4"), (5, "SC5"), (0, "S0")):
        out += base_rows(model, m, V[k])
        if m != "S0":
            out += contrast_rows(model, m, V[k], "U", VC["U"],
                                 sc_ln_N(nitems, S["U"]["items"]),
                                 sc_ln_E(worlds, S["U"]["worlds"]),
                                 labels)
            out += contrast_rows(model, m, V[k], "ET3", VC["ET-3"],
                                 sc_ln_N(nitems, S["ET-3"]["items"]),
                                 sc_ln_E(worlds, S["ET-3"]["worlds"]),
                                 labels)
    tE0 = gmean_gen(V[0]["TE"]) / gmean_gen(VC["U"]["TE"])
    tN0 = gmean_gen(V[0]["TN"]) / gmean_gen(VC["U"]["TN"])
    tasks = load_jsonl(os.path.join(XFAM, "tasks/xfam_A.jsonl"))
    tkeys = set(t["key"] for t in tasks)
    info = {"n_rows": len(rows), "n_items": len(items),
            "uniq_key_rep": len(set((r.get("key"), r.get("rep"))
                                    for r in rows)),
            "samples_per_item": sorted(set(len(d["samples"])
                                           for d in st.values())),
            "n_worlds": len(worlds), "n_N": len(nitems),
            "tasks_match": set(st) == tkeys,
            "class_counts": class_counts, "n_capped": ncap,
            "n_missing_cost": nmiss, "n_legs": nlegs,
            "n_legs_missing_cost": nmiss_legs,
            "stack_tE_ratio": tE0, "stack_tN_ratio": tN0,
            "pacc_pstar_labels": labels}
    return out, info, VC


def table14_check(model, S, VC):
    """Reproduce spec Table 14 values from re-scored comparators."""
    e = EXPECTED[model]
    fU, fE = gmean_gen(VC["U"]["F"]), gmean_gen(VC["ET-3"]["F"])
    got = {"fail_u": round(100 * fU, 1), "fail_et3": round(100 * fE, 1)}
    th, _, _ = ci_basic(comp_ln_N(S, "ET-3", "U"))
    got["uns"] = round(math.exp(th), 2)
    th, _, _ = ci_basic(comp_ln_E(S, "ET-3", "U"))
    got["set"] = round(math.exp(th), 2)
    mEa, mEb = gmean_gen(VC["ET-3"]["TE"]), gmean_gen(VC["U"]["TE"])
    mNa, mNb = gmean_gen(VC["ET-3"]["TN"]), gmean_gen(VC["U"]["TN"])
    pv, _ = pstar_of(mEa, mEb, mNa, mNb)
    got["pstar"] = round(pv, 3) if pv is not None else pv
    miss = {}
    for k in ("fail_u", "fail_et3", "uns", "set", "pstar"):
        if got[k] != e[k]:
            miss[k] = {"got": got[k], "expected": e[k]}
            print("MISMATCH %s %s: got %s expected %s"
                  % (model, k, got[k], e[k]), flush=True)
    return {"got": got, "expected": e, "mismatch": miss}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None,
                    help="comma list among anchor,20b,120b; "
                         "default: all with out_<m>_A/rows.jsonl")
    a = ap.parse_args()
    avail = [m for m in ("anchor", "20b", "120b")
             if os.path.exists(os.path.join(XFAM, "out_%s_A" % m,
                                             "rows.jsonl"))]
    want = avail if a.models is None else [m.strip() for m in
                                           a.models.split(",") if m.strip()]
    bad = [m for m in want if m not in ("anchor", "20b", "120b")]
    assert not bad, bad
    skipped = [m for m in ("anchor", "20b", "120b") if m not in want] + \
              [m for m in want if m not in avail]
    models = [m for m in want if m in avail]
    for m in sorted(set(skipped)):
        print("SKIP %s: no out_%s_A/rows.jsonl yet" % (m, m), flush=True)
    allrows, infos, checks = [], {}, {"comparators": {}}
    for m in ("anchor", "20b", "120b"):
        S, n, nm = comp_stats(m)
        VC = build_vg_comp(S)
        checks["comparators"][m] = dict(table14_check(m, S, VC), n_legs=n,
                                        n_missing_cost=nm)
    for m in models:
        out, info, VC = derive_model(m)
        allrows += out
        infos[m] = info
        print("DONE %s rows=%d items=%d worlds=%d N=%d capped=%d classes=%s"
              % (m, info["n_rows"], info["n_items"], info["n_worlds"],
                 info["n_N"], info["n_capped"],
                 json.dumps(info["class_counts"], sort_keys=True)),
              flush=True)
    with open(os.path.join(HERE, "partA_A.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "method", "estimand",
                                          "est", "lo", "hi", "n"])
        w.writeheader()
        for r in allrows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    checks.update({"spec_sha256": SPEC_SHA, "seed": SEED, "boot_B": BOOT_B,
                   "cap": CAP, "use_x3": True, "models": models,
                   "skipped": sorted(set(skipped)), "per_model": infos})
    with open(os.path.join(HERE, "checks_A.json"), "w") as f:
        json.dump(checks, f, indent=1, sort_keys=True, default=str)
    print("wrote partA_A.csv (%d rows) checks_A.json" % len(allrows),
          flush=True)


def fail_of(rs):
    reps = sorted(set(r.get("rep", 0) for r in rs))
    out = []
    for rp in reps:
        q = [r for r in rs if r.get("rep", 0) == rp]
        out.append(1.0 if any(_fr(r) for r in q) else 0.0)
    return float(np.mean(out))


def _fr(r):
    if r.get("cap"):
        return 1.0
    cands = r["_cands"]
    g = str(r.get("gold", "NONE"))
    ex = "a" if g == cands.get("a") else ("b" if g == cands.get("b") else None)
    return 0.0 if (ex is not None and r.get("cls") == ex) else 1.0


def conf_of(rs):
    reps = sorted(set(r.get("rep", 0) for r in rs))
    out = []
    for rp in reps:
        q = [r for r in rs if r.get("rep", 0) == rp]
        out.append(1.0 if any(r.get("cls") == "CONFLICT" for r in q) else 0.0)
    return float(np.mean(out))


def vg_new():
    return {"G1": [], "G2": [], "G3": []}


def pstar_of(mEa, mEb, mNa, mNb):
    """R1.2: cost breakeven with direction. D(p)=(1-p)*dE-p*dN."""
    dE, dN = mEa - mEb, mNb - mNa
    if dE <= 0 and dN >= 0:
        return 0.0, "every p"
    if dE >= 0 and dN <= 0 and not (dE == 0 and dN == 0):
        return None, "never"
    p = dE / (dE + dN)
    if dE > 0 and dN > 0:
        return p, "p >= %.4f" % p
    if dE < 0 and dN < 0:
        return p, "p <= %.4f" % p
    if p <= 0:
        return 0.0, "every p"
    if p >= 1:
        return None, "never"
    return p, "%.4f" % p


def pacc_of(eA, eB, hA, hB):
    """R1.2: accuracy crossing with direction. D(p)=(1-p)*a+p*b."""
    a, b = eB - eA, hA - hB
    if a >= 0 and b >= 0:
        return 0.0, "every p"
    if a <= 0 and b <= 0 and not (a == 0 and b == 0):
        return None, "never"
    p = a / (a - b)
    if a > 0 and b < 0:
        return p, "p <= %.4f" % p
    if a < 0 and b > 0:
        return p, "p >= %.4f" % p
    if p <= 0:
        return 0.0, "every p"
    if p >= 1:
        return None, "never"
    return p, "%.4f" % p


def paired_boot(EA, EB, NA, NB, fn):
    """Percentile CI over paired cluster resamples; edges->0/NaN."""
    rng = np.random.default_rng(SEED)
    gs = ("G1", "G2", "G3")
    P = []
    for _ in range(BOOT_B):
        mE = []
        for g in gs:
            a = rng.choice(np.asarray(EA[g]), len(EA[g]), replace=True)
            b = rng.choice(np.asarray(EB[g]), len(EB[g]), replace=True)
            mE.append((float(np.mean(a)), float(np.mean(b))))
        mN = []
        for g in gs:
            a = rng.choice(np.asarray(NA[g]), len(NA[g]), replace=True)
            b = rng.choice(np.asarray(NB[g]), len(NB[g]), replace=True)
            mN.append((float(np.mean(a)), float(np.mean(b))))
        mEa = float(np.mean([x[0] for x in mE]))
        mEb = float(np.mean([x[1] for x in mE]))
        mNa = float(np.mean([x[0] for x in mN]))
        mNb = float(np.mean([x[1] for x in mN]))
        v, _ = fn(mEa, mEb, mNa, mNb)
        P.append(0.0 if v == 0.0 else (np.nan if v is None else v))
    P = np.asarray(P, dtype=float)
    fin = P[np.isfinite(P)]
    if len(fin) == 0:
        return None, None, 1.0
    return (float(np.quantile(fin, 0.025)),
            float(np.quantile(fin, 0.975)), float(1 - len(fin) / len(P)))


if __name__ == "__main__":
    main()
