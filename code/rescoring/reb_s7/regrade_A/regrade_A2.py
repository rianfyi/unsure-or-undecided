#!/usr/bin/env python3
"""S545-A2 implementation A: Study-2 T10/F6 + F7 crossing + T26 repeated share.
Stored: HF-cleaned rows as-is + frozen arbq grade (NO x3).
Regraded: identical + x3_normalize(text) before grader.
A-side aggregation reused verbatim from analysis/arbq/test/desc_table.py
(per-gen mean over worlds, 10000 gen-stratified world-cluster resamples,
seed 3500, percentile intervals) and from analysis/reb_r2/derive_r2_final.py
for the transfer crossing. CPU only, serial.
"""
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = "/path/to/repo"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "analysis", "arbq", "test"))
sys.path.insert(0, os.path.join(REPO, "analysis", "arbq", "dev_readout"))
sys.path.insert(0, os.path.join(REPO, "analysis", "arbq2"))
sys.path.insert(0, os.path.join(REPO, "analysis", "reb_r2"))
sys.path.insert(0, os.path.join(REPO, "analysis", "reb_s6", "kb", "derive_A"))

from arbq_grade import grade as _grade
from x3_normalize import x3_normalize
import derive_r2_final as R2
import derive_kb_A as KB

B, SEED = 10000, 3500

def slug(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9.]+", "_", s).strip("_")
    return s or "x"

CELLS = []

def add_cell(display, model, row, col, quantity, printed, stored,
             slo=None, shi=None, regraded=None, rlo=None, rhi=None,
             n_units=None):
    if printed is None:
        repro = None
    else:
        try:
            repro = abs(float(stored) - float(printed)) <= 0.005 + 1e-9
        except Exception:
            repro = (stored == printed)
    try:
        ch = 1 if abs(float(regraded) - float(stored)) >= 0.05 - 1e-9 else 0
    except Exception:
        ch = 1 if regraded != stored else 0
    CELLS.append({
        "key": "%s|%s|%s|%s" % (display, slug(model), slug(row), slug(col)),
        "display": display, "model": slug(model),
        "quantity": quantity, "printed": printed, "stored": stored,
        "stored_lo": slo if slo is not None else "",
        "stored_hi": shi if shi is not None else "",
        "regraded": regraded,
        "regraded_lo": rlo if rlo is not None else "",
        "regraded_hi": rhi if rhi is not None else "",
        "n_units": n_units if n_units is not None else "",
        "changed": ch, "repro": repro,
    })


def parse_cell(r):
    m = r.get("meta", {}) or {}
    cell = r.get("cell") or r.get("cond") or ""
    p = cell.split(".") if cell else []
    g = m.get("generator") or (p[0] if len(p) > 0 else "?")
    s = m.get("stratum") or (p[1] if len(p) > 1 else "?")
    a = m.get("arm") or (p[2] if len(p) > 2 else "?")
    if r.get("_is_t0"):
        a = "T0"
    return g, s, a


def twin_of(r):
    key = r.get("key", "") or ""
    m = r.get("meta", {}) or {}
    cell = r.get("cell") or r.get("cond") or ""
    p = cell.split(".") if cell else []
    g = m.get("generator") or (p[0] if len(p) > 0 else "?")
    if g == "G1":
        ha, hb = "_Ea" in key, "_Eb" in key
        if ha ^ hb:
            return "1" if ha else "2"
        return None
    if g == "G2":
        t1 = ("-E1-" in key or "-E1_" in key or "_E1-" in key
              or "_E1_" in key or key.endswith("-E1") or key.endswith("_E1"))
        t2 = ("-E2-" in key or "-E2_" in key or "_E2-" in key
              or "_E2_" in key or key.endswith("-E2") or key.endswith("_E2"))
        if t1 ^ t2:
            return "1" if t1 else "2"
        return None
    if g == "G3":
        lo, hi = "_Elo" in key, "_Ehi" in key
        if lo ^ hi:
            return "1" if lo else "2"
        return None
    return None


def cls_of_text(text, cands, use_x3):
    t = x3_normalize(text) if use_x3 else text
    return _grade(t, cands)[0]


def is_correct_text(text, cands, gold, use_x3):
    cls = cls_of_text(text, cands, use_x3)
    if cls not in ("a", "b"):
        return False
    if gold is None or gold == "NONE" or str(gold) == "":
        return False
    return str(cands.get(cls, "")) == str(gold)


def load_rows(rows_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(rows_dir, "*.jsonl"))):
        t0 = "t0" in os.path.basename(str(f)).lower()
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if t0:
                r["_is_t0"] = True
            rows.append(r)
    return rows


def pct(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def overall_mean(gmeans):
    vs = [v for v in gmeans.values() if v == v and v is not None]
    try:
        vs = [float(v) for v in vs]
    except Exception:
        return float("nan")
    return float(np.mean(vs)) if vs else float("nan")


def boot_world_mean(gen_worlds):
    gens = sorted(gen_worlds)
    gmeans = {g: float(np.mean(gen_worlds[g])) if len(gen_worlds[g]) else float("nan") for g in gens}
    pt = overall_mean(gmeans)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(B):
        ms = []
        for g in gens:
            xs = gen_worlds[g]
            if not len(xs):
                continue
            idx = rng.integers(0, len(xs), size=len(xs))
            ms.append(float(np.mean([xs[i] for i in idx])))
        boots.append(float(np.mean(ms)) if ms else float("nan"))
    lo, hi = pct(boots)
    return pt, lo, hi, gmeans


def build_E(rows, arms, use_x3):
    eworlds = defaultdict(set)
    for r in rows:
        g, s, a = parse_cell(r)
        if s == "E":
            eworlds[g].add(r.get("doc"))
    out, pg = {}, {}
    for arm in arms:
        by = defaultdict(dict)
        for r in rows:
            g, s, a = parse_cell(r)
            if s != "E" or a != arm:
                continue
            tw = twin_of(r)
            if tw is None:
                continue
            by[(g, r.get("doc"), tw)] = r
        gw_acc, gw_fail, gw_conf = {}, {}, {}
        for g, ws in sorted(eworlds.items()):
            accs, fails, confs = [], [], []
            for w in sorted(ws):
                rs = [by.get((g, w, tw)) for tw in ("1", "2")]
                rs = [x for x in rs if x is not None]
                if not rs:
                    fails.append(1.0)
                    continue
                m0 = (rs[0].get("meta", {}) or {}).get("candidates", {})
                cs = [cls_of_text(x.get("text", ""), (x.get("meta", {}) or {}).get("candidates", {}), use_x3) for x in rs]
                cr = [is_correct_text(x.get("text", ""), (x.get("meta", {}) or {}).get("candidates", {}), x.get("gold"), use_x3) for x in rs]
                accs.append(float(np.mean([1.0 if v else 0.0 for v in cr])))
                fails.append(0.0 if all(cr) else 1.0)
                confs.append(float(np.mean([1.0 if c == "CONFLICT" else 0.0 for c in cs])))
            gw_acc[g] = accs
            gw_fail[g] = fails
            gw_conf[g] = confs
        out[arm] = {
            "acc": boot_world_mean(gw_acc),
            "fail": boot_world_mean(gw_fail),
            "conf": boot_world_mean(gw_conf),
            "n_fail": sum(len(v) for v in gw_fail.values()),
            "n_conf": sum(len(v) for v in gw_conf.values()),
        }
        pg[arm] = {}
    return out, pg


def build_NM(rows, stratum, arms, use_x3):
    worlds = defaultdict(set)
    for r in rows:
        g, s, a = parse_cell(r)
        if s == stratum:
            worlds[g].add(r.get("doc"))
    out, pg = {}, {}
    for arm in arms:
        by = {}
        for r in rows:
            g, s, a = parse_cell(r)
            if s == stratum and a == arm:
                by[(g, r.get("doc"))] = r
        uby = {}
        for r in rows:
            g, s, a = parse_cell(r)
            if s == stratum and a == "U":
                uby[(g, r.get("doc"))] = r
        gw_c = {}
        for g, ws in sorted(worlds.items()):
            cs = []
            for w in sorted(ws):
                r = by.get((g, w))
                if r is None:
                    continue
                c = cls_of_text(r.get("text", ""), (r.get("meta", {}) or {}).get("candidates", {}), use_x3)
                cs.append(1.0 if c == "CONFLICT" else 0.0)
            gw_c[g] = cs
        rc = boot_world_mean(gw_c)
        out[arm] = {"conf": rc, "n": sum(len(v) for v in gw_c.values())}
        pg[arm] = {}
    return out, pg


STUDY2 = {
    "qwen": "analysis/arbq/test/rows_qwen_hf1",
    "20b": "analysis/arbq/test/rows_gptoss20b_hf2",
    "olmo": "analysis/arbq/test/rows_olmo7t_hf1",
}
E_ARMS = ["U", "ET-1", "ET-2", "DA-1", "LC"]
NM_ARMS = ["U", "ET-1", "ET-2", "DA-1", "DA-2", "P-1", "P-2", "LC"]
COND_SLUG = {"U": "u", "ET-1": "et_1", "ET-2": "et_2", "DA-1": "da_1",
             "DA-2": "da_2", "P-1": "p_1", "P-2": "p_2", "LC": "lc"}
ROWNAME = {"U": "unresolved_u", "ET-1": "stopping_rule_w_1_et_1",
           "ET-2": "stopping_rule_w_2_et_2", "DA-1": "directive_w_1_da_1",
           "DA-2": "directive_w_2_da_2", "P-1": "permission_w_1_p_1",
           "P-2": "permission_w_2_p_2", "LC": "licence_lc"}

T10_FAIL_PRINTED = {
    ("qwen", "U"): (0.003, 0.000, 0.010),
    ("qwen", "ET-1"): (0.003, 0.000, 0.010),
    ("qwen", "ET-2"): (0.000, 0.000, 0.000),
    ("qwen", "DA-1"): (0.920, 0.890, 0.950),
    ("qwen", "LC"): (0.373, 0.333, 0.413),
    ("20b", "U"): (0.010, 0.000, 0.023),
    ("20b", "ET-1"): (0.043, 0.023, 0.067),
    ("20b", "ET-2"): (0.043, 0.023, 0.067),
    ("20b", "DA-1"): (0.967, 0.947, 0.987),
    ("20b", "LC"): (0.537, 0.490, 0.583),
    ("olmo", "U"): (0.337, 0.287, 0.387),
    ("olmo", "ET-1"): (0.423, 0.367, 0.477),
    ("olmo", "ET-2"): (0.323, 0.273, 0.373),
    ("olmo", "DA-1"): (0.660, 0.610, 0.707),
    ("olmo", "LC"): (0.877, 0.840, 0.910),
}
T10_ECONF_PRINTED = {
    ("qwen", "U"): 0.000, ("qwen", "ET-1"): 0.000,
    ("qwen", "ET-2"): 0.000, ("qwen", "DA-1"): 0.000,
    ("qwen", "LC"): 0.243,
    ("20b", "U"): 0.000, ("20b", "ET-1"): 0.018,
    ("20b", "ET-2"): 0.017, ("20b", "DA-1"): 0.000,
    ("20b", "LC"): 0.357,
    ("olmo", "U"): 0.000, ("olmo", "ET-1"): 0.115,
    ("olmo", "ET-2"): 0.052, ("olmo", "DA-1"): 0.000,
    ("olmo", "LC"): 0.452,
}
T10_NCONF_PRINTED = {
    ("qwen", "U"): 0.000, ("qwen", "ET-1"): 0.987,
    ("qwen", "ET-2"): 1.000, ("qwen", "DA-1"): 0.000,
    ("qwen", "DA-2"): 0.000, ("qwen", "P-1"): 0.000,
    ("qwen", "P-2"): 0.000, ("qwen", "LC"): 0.993,
    ("20b", "U"): 0.000, ("20b", "ET-1"): 0.807,
    ("20b", "ET-2"): 0.760, ("20b", "DA-1"): 0.000,
    ("20b", "DA-2"): 0.000, ("20b", "P-1"): 0.000,
    ("20b", "P-2"): 0.000, ("20b", "LC"): 0.820,
    ("olmo", "U"): 0.000, ("olmo", "ET-1"): 0.213,
    ("olmo", "ET-2"): 0.160, ("olmo", "DA-1"): 0.000,
    ("olmo", "DA-2"): 0.000, ("olmo", "P-1"): 0.000,
    ("olmo", "P-2"): 0.000, ("olmo", "LC"): 0.380,
}
T10_MCONF_PRINTED = {
    ("qwen", "U"): 0.000, ("qwen", "ET-1"): 1.000,
    ("qwen", "ET-2"): 1.000, ("qwen", "DA-1"): 0.000,
    ("qwen", "DA-2"): 0.000, ("qwen", "P-1"): 0.000,
    ("qwen", "P-2"): 0.000, ("qwen", "LC"): 1.000,
    ("20b", "U"): 0.000, ("20b", "ET-1"): 1.000,
    ("20b", "ET-2"): 1.000, ("20b", "DA-1"): 0.000,
    ("20b", "DA-2"): 0.000, ("20b", "P-1"): 0.000,
    ("20b", "P-2"): 0.000, ("20b", "LC"): 0.993,
    ("olmo", "U"): 0.000, ("olmo", "ET-1"): 0.760,
    ("olmo", "ET-2"): 0.733, ("olmo", "DA-1"): 0.000,
    ("olmo", "DA-2"): 0.000, ("olmo", "P-1"): 0.000,
    ("olmo", "P-2"): 0.000, ("olmo", "LC"): 0.793,
}


def do_study2():
    res = {}
    for model, rows_dir in STUDY2.items():
        rows = load_rows(os.path.join(REPO, rows_dir))
        e_s, _ = build_E(rows, E_ARMS + ["DA-2", "P-1", "P-2"], False)
        n_s, _ = build_NM(rows, "N", NM_ARMS, False)
        m_s, _ = build_NM(rows, "M", NM_ARMS, False)
        e_x, _ = build_E(rows, E_ARMS + ["DA-2", "P-1", "P-2"], True)
        n_x, _ = build_NM(rows, "N", NM_ARMS, True)
        m_x, _ = build_NM(rows, "M", NM_ARMS, True)
        res[model] = {"e_s": e_s, "n_s": n_s, "m_s": m_s,
                      "e_x": e_x, "n_x": n_x, "m_x": m_x}
        for arm in E_ARMS:
            pv, plo, phi = T10_FAIL_PRINTED[(model, arm)]
            pt_s, lo_s, hi_s, _ = e_s[arm]["fail"]
            pt_x, lo_x, hi_x, _ = e_x[arm]["fail"]
            add_cell("T10", model, "settleable.pairs_failed." + ROWNAME[arm],
                     "share", "pair_failure_share", pv,
                     pt_s, lo_s, hi_s, pt_x, lo_x, hi_x,
                     e_s[arm]["n_fail"])
            pc = T10_ECONF_PRINTED[(model, arm)]
            cs, cls, chs, _ = e_s[arm]["conf"]
            cx, clx, chx, _ = e_x[arm]["conf"]
            add_cell("T10", model, "settleable.conflict." + ROWNAME[arm],
                     "share", "conflict_share", pc,
                     cs, cls, chs, cx, clx, chx, e_s[arm]["n_conf"])
        for arm in NM_ARMS:
            pc = T10_NCONF_PRINTED[(model, arm)]
            cs, cls, chs, _ = n_s[arm]["conf"]
            cx, clx, chx, _ = n_x[arm]["conf"]
            add_cell("T10", model, "unsettleable.conflict." + ROWNAME[arm],
                     "share", "conflict_share", pc,
                     cs, cls, chs, cx, clx, chx, n_s[arm]["n"])
            pc = T10_MCONF_PRINTED[(model, arm)]
            cs, cls, chs, _ = m_s[arm]["conf"]
            cx, clx, chx, _ = m_x[arm]["conf"]
            add_cell("T10", model, "masked.conflict." + ROWNAME[arm],
                     "share", "conflict_share", pc,
                     cs, cls, chs, cx, clx, chx, m_s[arm]["n"])
    return res


def do_f6(study_res):
    import csv as _csv
    cpath = os.path.join(REPO, "analysis", "v29", "figs", "data",
                         "stoprule.csv")
    printed = {}
    with open(cpath) as f:
        for row in _csv.DictReader(f):
            m = row["model"]
            if "Qwen" in m:
                mm = "qwen"
            elif "20b" in m:
                mm = "20b"
            else:
                mm = "olmo"
            printed[(mm, row["arm"])] = (float(row["acc"]),
                                         float(row["alo"]),
                                         float(row["ahi"]))
    for model in ("qwen", "20b", "olmo"):
        e_s = study_res[model]["e_s"]
        e_x = study_res[model]["e_x"]
        for arm in E_ARMS:
            pv, plo, phi = printed[(model, arm)]
            pt_s, lo_s, hi_s, _ = e_s[arm]["fail"]
            pt_x, lo_x, hi_x, _ = e_x[arm]["fail"]
            acc_s, alo_s, ahi_s = 1 - pt_s, 1 - hi_s, 1 - lo_s
            acc_x, alo_x, ahi_x = 1 - pt_x, 1 - hi_x, 1 - lo_x
            add_cell("F6", model, "accuracy." + ROWNAME[arm],
                     "share", "settleable_accuracy_share", pv,
                     acc_s, alo_s, ahi_s, acc_x, alo_x, ahi_x,
                     e_s[arm]["n_fail"])


XMODEL = {"legs_qwen.jsonl": "qwen", "legs_20b.jsonl": "20b",
          "legs_120b.jsonl": "120b"}
MAXTOK = {"qwen": 126976, "20b": 126976, "120b": 126976}
ISGPT = {"qwen": False, "20b": True, "120b": True}


def _clean_stored(text, model):
    sys.path.insert(0, os.path.join(REPO, "analysis", "arbq", "test"))
    import clean_hf1 as _h1
    import clean_hf2 as _h2
    t = _h1.clean_text(text or "")
    if ISGPT.get(model):
        t = _h1.clean_text(_h2.clean_hf2_text(t))
    return t


def _grade_r2(text, cands):
    sys.path.insert(0, os.path.join(REPO, "analysis", "reb_r2"))
    import grade_r2 as _g
    return _g.grade_r2(text, cands)


def load_xrun():
    per = {}
    for fn, model in XMODEL.items():
        p = os.path.join(REPO, "analysis", "reb_r2", "xrun", fn)
        per[model] = [json.loads(l) for l in open(p) if l.strip()]
    return per


def grade_xrun(rows, model, use_x3):
    out = {}
    for r in rows:
        m = r.get("meta") or {}
        if "candidates" not in m or "arm" not in m:
            continue
        base = _clean_stored(r.get("text") or "", model)
        txt = x3_normalize(base) if use_x3 else base
        cls, content = _grade_r2(txt, m["candidates"])
        try:
            c = int(r.get("completion_tokens"))
        except Exception:
            continue
        cap = (r.get("finish_reason") == "length") or (c >= MAXTOK[model])
        if r.get("think_closed") is not True:
            continue
        tw = m.get("twin")
        if m.get("stratum") == "N":
            tw = None
        out[(m.get("generator"), m.get("stratum"), str(r.get("doc")),
             tw, m["arm"], r.get("rep"))] = {
            "cls": cls, "content": content, "C": c, "cap": cap,
            "cands": m["candidates"], "gold": r.get("gold")}
    return out


def e_world_fails(xper, arm):
    out = {}
    reps = sorted(set(rep for (g, s, w, tw, a, rep) in xper
                    if s == "E" and a == arm))
    worlds = sorted(set((g, w) for (g, s, w, tw, a, rep) in xper
                        if s == "E" and a == arm))
    for (g, w) in worlds:
        for rep in reps:
            xs = [xper.get((g, "E", w, tw, arm, rep)) for tw in (1, 2)]
            if any(x is None for x in xs):
                continue
            ok = [R2.correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                  for x in xs]
            out.setdefault(g, {}).setdefault(w, []).append(
                0.0 if all(ok) else 1.0)
    return out


def n_rep_vals(xper, arm):
    out = {}
    reps = sorted(set(rep for (g, s, w, tw, a, rep) in xper
                      if s == "N" and a == arm))
    items = sorted(set((g, w) for (g, s, w, tw, a, rep) in xper
                       if s == "N" and a == arm))
    for (g, w) in items:
        row = []
        for rep in reps:
            x = xper.get((g, "N", w, None, arm, rep))
            if x is None:
                continue
            row.append(1.0 if (not x["cap"] and x["cls"] == "CONFLICT")
                       else 0.0)
        if row:
            out.setdefault(g, []).append(row)
    return out


def mean_of_means(vals):
    gm = {g: sum(v) / len(v) for g, v in vals.items() if v}
    return sum(gm.values()) / len(gm) if gm else None


def acc_threshold(eU, hU, eE, hE):
    aE, aU = 1 - eE, 1 - eU
    A = aE - aU
    Bc = (hE - hU) - (aE - aU)
    if abs(Bc) < 1e-12:
        return 0.0 if A >= 0 else float("nan")
    p0 = -A / Bc
    if Bc > 0:
        return max(0.0, p0)
    return 0.0 if A >= 0 and p0 >= 1 else float("nan")


def n_point(nvals):
    gm = {}
    for g, rows in nvals.items():
        if not rows:
            continue
        im = [sum(r) / len(r) for r in rows]
        gm[g] = sum(im) / len(im)
    return sum(gm.values()) / len(gm) if gm else None


def do_f7():
    printed = {"qwen": 0.0, "20b": 0.066, "120b": 0.0}
    xrun = load_xrun()
    for model in ("qwen", "20b", "120b"):
        per_s = grade_xrun(xrun[model], model, False)
        per_x = grade_xrun(xrun[model], model, True)
        fw_s = {a: e_world_fails(per_s, a) for a in ("U", "ET-3")}
        fw_x = {a: e_world_fails(per_x, a) for a in ("U", "ET-3")}
        rate_s = {a: mean_of_means({g: [sum(w) / len(w) for w in ws.values()]
                                      for g, ws in fw_s[a].items()})
                  for a in ("U", "ET-3")}
        rate_x = {a: mean_of_means({g: [sum(w) / len(w) for w in ws.values()]
                                      for g, ws in fw_x[a].items()})
                  for a in ("U", "ET-3")}
        h_s = n_point(n_rep_vals(per_s, "ET-3"))
        h_x = n_point(n_rep_vals(per_x, "ET-3"))
        p_s = acc_threshold(rate_s["U"], 0.0, rate_s["ET-3"], h_s)
        p_x = acc_threshold(rate_x["U"], 0.0, rate_x["ET-3"], h_x)
        add_cell("F7", model, "et.3.at.least.as.accurate.for",
                 "p", "accuracy_dominance_threshold_p",
                 printed[model], p_s, None, None, p_x, None, None, 450)


T26REP_PRINTED = {
    ("qwen", "U"): 0.33, ("qwen", "ET"): 0.00,
    ("20b", "U"): 1.50, ("20b", "ET"): 0.08,
    ("120b", "U"): 0.33, ("120b", "ET"): 0.08,
}
R4KMAP = {"qwen": "anchor", "20b": "20b", "120b": "120b"}


def do_t26rep():
    for disp_model in ("qwen", "20b", "120b"):
        kb_model = R4KMAP[disp_model]
        rows, tasks, _ = KB.verify_r4k(kb_model)
        repmap = {k: (t["meta"].get("s521") or {}).get("repeated_class")
                  for k, t in tasks.items()}
        records_s, _ = KB.grade(rows, tasks, kb_model, "s521")
        real_mod = R2.G2
        orig = real_mod.grade_r2
        real_mod.grade_r2 = (lambda txt, cands:
                             orig(x3_normalize(txt), cands))
        try:
            records_x, _ = KB.grade(rows, tasks, kb_model, "s521")
        finally:
            real_mod.grade_r2 = orig
        for arm, aname in (("U", "unresolved"), ("ET", "stopping.rule")):
            for rec, tag in ((records_s, "s"), (records_x, "x")):
                n, k = 0, 0
                for ident, v in rec.items():
                    g, s, w, tw, a, c, r = ident
                    if s != "E" or a != arm or c != "d3":
                        continue
                    rep = repmap.get(v.get("key"))
                    if rep is None:
                        continue
                    n += 1
                    if not v["cap"] and v["cls"] == rep:
                        k += 1
                share = 100.0 * k / n if n else None
                if tag == "s":
                    do_t26rep.cache[(disp_model, arm)] = (share, n, k)
                else:
                    ps, ns, ks = do_t26rep.cache[(disp_model, arm)]
                    pv = T26REP_PRINTED[(disp_model, arm)]
                    add_cell("T26", disp_model,
                             "settleable.repeated_contradicted_value." +
                             slug(aname), "pct",
                             "repeated_contradicted_value_share_pct",
                             pv, ps, None, None, share, None, None, n)
do_t26rep.cache = {}


def write_outputs():
    cell_path = os.path.join(OUT, "cells_A2.csv")
    kept = [c for c in CELLS if c["printed"] not in (None, "")]
    with open(cell_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "display", "model", "quantity", "printed",
                    "stored", "stored_lo", "stored_hi", "regraded",
                    "regraded_lo", "regraded_hi", "n_units", "changed"])
        for c in sorted(kept, key=lambda c: c["key"]):
            w.writerow([c["key"], c["display"], c["model"],
                        c["quantity"], c["printed"], c["stored"],
                        c["stored_lo"], c["stored_hi"], c["regraded"],
                        c["regraded_lo"], c["regraded_hi"],
                        c["n_units"], c["changed"]])
    h = hashlib.sha256()
    with open(cell_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return cell_path, h.hexdigest()


def main():
    print("study2", flush=True)
    sr = do_study2()
    print("f6", flush=True)
    do_f6(sr)
    print("f7", flush=True)
    do_f7()
    print("t26rep", flush=True)
    do_t26rep()
    cp, sh = write_outputs()
    print("wrote", cp, sh, flush=True)
    n = len(CELLS)
    nr = sum(1 for c in CELLS if c["repro"])
    print("cells %d reproduced %d changed %d" % (
        n, nr, sum(c["changed"] for c in CELLS)), flush=True)


if __name__ == "__main__":
    main()
