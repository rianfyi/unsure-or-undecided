#!/usr/bin/env python3
"""S545 implementation A: re-score known-answer cells with x3_normalize.

Stored path: HF1 clean, plus HF2 for gpt-oss, then the frozen grader
(grade_r2 / arbq frozen grade), NO x3. Regraded path: identical plus
x3_normalize after HF1/HF2 and before the grader. Bootstraps, seeds,
draw counts and interval methods are reused verbatim from the A-side
derivation modules (imported read-only from the repo).
CPU only. Writes only into this directory.
"""
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

REPO = "/path/to/repo"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "analysis", "reb_r2"))
sys.path.insert(0, os.path.join(REPO, "analysis", "reb_s6", "kb", "derive_A"))
import derive_r2_final as R2
import derive_kb_A as KB


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H1 = load_mod("h1", REPO + "/analysis/arbq/test/clean_hf1.py")
H2 = load_mod("h2", REPO + "/analysis/arbq/test/clean_hf2.py")
G2 = load_mod("g2", REPO + "/analysis/reb_r2/grade_r2.py")
X3 = load_mod("x3", REPO + "/analysis/arbq2/x3_normalize.py")
GR = load_mod("gr", REPO + "/analysis/arbq/dev_readout/arbq_grade.py")
_STORED_GRADE = G2.grade_r2

MAXTOK = {"qwen": 126976, "20b": 126976, "120b": 126976,
          "anchor": 126976, "olmo": 61440}
ISGPT = {"qwen": False, "anchor": False, "20b": True, "120b": True,
         "olmo": False}


def clean_stored(text, model):
    t = H1.clean_text(text or "")
    if ISGPT[model]:
        t = H1.clean_text(H2.clean_hf2_text(t))
    return t


def clean_x3(text, model):
    return X3.x3_normalize(clean_stored(text, model))


def valid_row(r, model):
    try:
        c = int(r.get("completion_tokens"))
    except Exception:
        return None
    cap = (r.get("finish_reason") == "length") or (c >= MAXTOK[model])
    if r.get("think_closed") is not True:
        return None
    return c, cap


def slug(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9.]+", "_", s).strip("_")
    return s or "x"


CELLS = []
MOVES = []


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
        "key": "%s|%s|%s|%s" % (display, slug(model),
                                slug(row), slug(col)),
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


XMODEL = {"legs_qwen.jsonl": "qwen", "legs_20b.jsonl": "20b",
          "legs_120b.jsonl": "120b"}


def load_xrun():
    per = {}
    for fn, model in XMODEL.items():
        p = os.path.join(REPO, "analysis", "reb_r2", "xrun", fn)
        rows = [json.loads(l) for l in open(p) if l.strip()]
        per[model] = rows
    return per


def grade_xrun_rows(rows, model, use_x3):
    out = {}
    n_invalid = 0
    for r in rows:
        m = r.get("meta") or {}
        if "candidates" not in m or "arm" not in m:
            n_invalid += 1
            continue
        txt = clean_x3(r.get("text") or "", model) if use_x3 \
            else clean_stored(r.get("text") or "", model)
        cls, content = _STORED_GRADE(txt, m["candidates"])
        v = valid_row(r, model)
        if v is None:
            n_invalid += 1
            continue
        c, cap = v
        tw = m.get("twin")
        try:
            tw = int(str(tw)) if tw is not None else None
        except Exception:
            pass
        if m.get("stratum") == "N":
            tw = None
        out[(m.get("generator"), m.get("stratum"), str(r.get("doc")),
             tw, m["arm"], r.get("rep"))] = {
            "cls": cls, "content": content, "C": c, "cap": cap,
            "cands": m["candidates"], "gold": r.get("gold")}
    return out, n_invalid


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


TRANSFER_PRINTED = {
    ("qwen", "U"): 0.0, ("qwen", "ET-3"): 0.0,
    ("20b", "U"): 0.8, ("20b", "ET-3"): 7.5,
    ("120b", "U"): 23.7, ("120b", "ET-3"): 10.0,
    ("qwen", "diff"): 0.0, ("20b", "diff"): 6.7,
    ("120b", "diff"): -13.7,
    ("qwen", "h"): 100.0, ("20b", "h"): 94.0, ("120b", "h"): 95.0,
}


def do_transfer(xrun):
    res = {}
    for model, rows in xrun.items():
        per_s, ni_s = grade_xrun_rows(rows, model, False)
        per_x, ni_x = grade_xrun_rows(rows, model, True)
        fw_s = {a: e_world_fails(per_s, a) for a in ("U", "ET-3")}
        fw_x = {a: e_world_fails(per_x, a) for a in ("U", "ET-3")}
        rate_s = {a: mean_of_means({g: [sum(w) / len(w) for w in ws.values()]
                                   for g, ws in fw_s[a].items()})
                  for a in ("U", "ET-3")}
        rate_x = {a: mean_of_means({g: [sum(w) / len(w) for w in ws.values()]
                                   for g, ws in fw_x[a].items()})
                  for a in ("U", "ET-3")}
        n_worlds = sum(len(ws) for ws in fw_s["U"].values())
        for a in ("U", "ET-3"):
            add_cell("T14", model, "pairs.failed.%s" % slug(a),
                     "pct", "failure_share_pct",
                     TRANSFER_PRINTED[(model, a)], 100 * rate_s[a],
                     None, None, 100 * rate_x[a], None, None, n_worlds)
            add_cell("T5", model, "pairs.failed.%s" % slug(a),
                     "pct", "failure_share_pct",
                     TRANSFER_PRINTED[(model, a)], 100 * rate_s[a],
                     None, None, 100 * rate_x[a], None, None, n_worlds)
        th_s, lo_s, hi_s, _ = R2.boot_world_contrast(
            {g: dict(ws) for g, ws in fw_s["ET-3"].items()},
            {g: dict(ws) for g, ws in fw_s["U"].items()})
        th_x, lo_x, hi_x, _ = R2.boot_world_contrast(
            {g: dict(ws) for g, ws in fw_x["ET-3"].items()},
            {g: dict(ws) for g, ws in fw_x["U"].items()})
        add_cell("T5", model, "settleable.failure.difference",
                 "points", "failure_diff_pp",
                 TRANSFER_PRINTED[(model, "diff")], 100 * th_s,
                 100 * lo_s, 100 * hi_s, 100 * th_x, 100 * lo_x,
                 100 * hi_x, n_worlds)
        nval_s = n_rep_vals(per_s, "ET-3")
        nval_x = n_rep_vals(per_x, "ET-3")
        h_s, hlo_s, hhi_s, _ = R2.boot_world_share(nval_s)
        h_x, hlo_x, hhi_x, _ = R2.boot_world_share(nval_x)
        n_n = sum(len(v) for v in nval_s.values())
        add_cell("T5", model, "unsettleable.conflict.share", "pct",
                 "conflict_share_pct", TRANSFER_PRINTED[(model, "h")],
                 100 * h_s, 100 * hlo_s, 100 * hhi_s, 100 * h_x,
                 100 * hlo_x, 100 * hhi_x, n_n)
        res[model] = {"rate_s": rate_s, "rate_x": rate_x, "h_s": h_s,
                      "h_x": h_x, "per_s": per_s, "per_x": per_x,
                      "fw_s": fw_s, "fw_x": fw_x}
    return res


R2BMODEL = {"qwen": "qwen", "20b": "20b", "120b": "120b"}
T24_SETTL = {
    ("qwen", "stopping.rule"): 0.0, ("qwen", "brevity"): 0.7,
    ("qwen", "token.budget"): 0.3, ("qwen", "conflict.handling"): 0.0,
    ("qwen", "abstention"): 0.3, ("qwen", "reduced.reasoning"): 0.3,
    ("20b", "stopping.rule"): 6.7, ("20b", "brevity"): 1.8,
    ("20b", "token.budget"): 3.2, ("20b", "conflict.handling"): 25.8,
    ("20b", "abstention"): 2.8, ("20b", "reduced.reasoning"): 35.8,
    ("120b", "stopping.rule"): -13.7, ("120b", "brevity"): -2.3,
    ("120b", "token.budget"): 7.0, ("120b", "conflict.handling"): 37.0,
    ("120b", "abstention"): -15.0, ("120b", "reduced.reasoning"): 6.3,
}
T24_ABST = {
    ("qwen", "stopping.rule"): 100.0, ("qwen", "brevity"): 0.0,
    ("qwen", "token.budget"): 0.0, ("qwen", "conflict.handling"): 0.0,
    ("qwen", "abstention"): 93.0, ("qwen", "reduced.reasoning"): 0.0,
    ("20b", "stopping.rule"): 94.0, ("20b", "brevity"): 0.0,
    ("20b", "token.budget"): 0.0, ("20b", "conflict.handling"): 0.0,
    ("20b", "abstention"): 61.0, ("20b", "reduced.reasoning"): 0.0,
    ("120b", "stopping.rule"): 95.0, ("120b", "brevity"): 0.0,
    ("120b", "token.budget"): 0.0, ("120b", "conflict.handling"): 0.0,
    ("120b", "abstention"): 76.0, ("120b", "reduced.reasoning"): 0.0,
}


def load_r2b(model):
    tpath = os.path.join(REPO, "analysis", "reb_r2", "tasks", "r2B.jsonl")
    tasks = {}
    for line in open(tpath):
        line = line.strip()
        if line:
            r = json.loads(line)
            tasks[r["key"]] = r
    rpath = os.path.join(REPO, "analysis", "reb_r2", "data_final",
                         "out_%s_B" % R2BMODEL[model], "rows.jsonl")
    rows = {}
    for line in open(rpath):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows[(r["key"], r.get("rep", 0))] = r
    return tasks, rows


def grade_r2b(tasks, rows, model, use_x3):
    per = {}
    for (k, rep), r in rows.items():
        t = tasks.get(k)
        if t is None:
            continue
        m = t["meta"]
        txt = clean_x3(r.get("text") or "", model) if use_x3 \
            else clean_stored(r.get("text") or "", model)
        cls, content = _STORED_GRADE(txt, m["candidates"])
        v = valid_row(r, model)
        if v is None:
            continue
        c, cap = v
        per[(m["generator"], m["stratum"], str(t["doc"]), m.get("twin"),
             m["arm"], rep)] = {"cls": cls, "cap": cap,
                                "cands": m["candidates"], "gold": t["gold"]}
    return per


def r2b_efail(per, arm):
    out = {}
    reps = sorted(set(rep for (g, s, w, tw, a, rep) in per
                      if s == "E" and a == arm))
    worlds = sorted(set((g, w) for (g, s, w, tw, a, rep) in per
                        if s == "E" and a == arm))
    for (g, w) in worlds:
        for rep in reps:
            xs = [per.get((g, "E", w, tw, arm, rep)) for tw in (1, 2)]
            if any(x is None for x in xs):
                continue
            ok = [R2.correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                  for x in xs]
            out.setdefault(g, []).append(0.0 if all(ok) else 1.0)
    return out


def r2b_abst(per, arm):
    vals = []
    items = sorted(set((g, w) for (g, s, w, tw, a, rep) in per
                       if s == "N" and a == arm))
    for (g, w) in items:
        xs = [v for (gg, s, ww, tw, a, rep), v in per.items()
              if gg == g and s == "N" and ww == w and a == arm]
        if not xs:
            continue
        vals.append(sum(1.0 for x in xs
                        if not x["cap"] and x["cls"] in ("CONFLICT", "UNSURE"))
                    / len(xs))
    gm = defaultdict(list)
    for (g, w) in items:
        xs = [v for (gg, s, ww, tw, a, rep), v in per.items()
              if gg == g and s == "N" and ww == w and a == arm]
        if xs:
            gm[g].append(sum(1.0 for x in xs if not x["cap"] and
                             x["cls"] in ("CONFLICT", "UNSURE")) / len(xs))
    return mean_of_means(dict(gm)), sum(len(v) for v in gm.values())


def do_r2b(trans):
    for model in ("qwen", "20b", "120b"):
        tasks, rows = load_r2b(model)
        per_s = grade_r2b(tasks, rows, model, False)
        per_x = grade_r2b(tasks, rows, model, True)
        R2B_STORE[model] = (per_s, per_x)
        base_s = trans[model]["rate_s"]["U"]
        base_x = trans[model]["rate_x"]["U"]
        for arm, aname in (("BR", "brevity"), ("BB", "token.budget"),
                           ("BC", "conflict.handling"),
                           ("BA", "abstention"),
                           ("BO", "reduced.reasoning")):
            fs = mean_of_means(r2b_efail(per_s, arm))
            fx = mean_of_means(r2b_efail(per_x, arm))
            nw = sum(len(v) for v in r2b_efail(per_s, arm).values())
            add_cell("T24", model, "settl.%s" % slug(aname), "points",
                     "failure_change_pp", T24_SETTL[(model, aname)],
                     100 * (fs - base_s), None, None,
                     100 * (fx - base_x), None, None, nw)
            a_s, n_n = r2b_abst(per_s, arm)
            a_x, _ = r2b_abst(per_x, arm)
            add_cell("T24", model, "abst.%s" % slug(aname), "pct",
                     "abstention_share_pct", T24_ABST[(model, aname)],
                     100 * a_s, None, None, 100 * a_x, None, None, n_n)
        ds = 100 * (trans[model]["rate_s"]["ET-3"] -
                    trans[model]["rate_s"]["U"])
        dx = 100 * (trans[model]["rate_x"]["ET-3"] -
                    trans[model]["rate_x"]["U"])
        add_cell("T24", model, "settl.stopping.rule", "points",
                 "failure_change_pp", T24_SETTL[(model, "stopping.rule")],
                 ds, None, None, dx, None, None, 300)
        add_cell("T24", model, "abst.stopping.rule", "pct",
                 "abstention_share_pct",
                 T24_ABST[(model, "stopping.rule")],
                 100 * trans[model]["h_s"], None, None,
                 100 * trans[model]["h_x"], None, None, 150)


def diag_failclass(cls, exp, cap):
    if cap:
        return "capped"
    if cls == exp:
        return "correct"
    if cls == "CONFLICT":
        return "CONFLICT"
    if cls == "BOTH":
        return "BOTH"
    if cls == "NONE":
        return "NONE"
    return "other value"


def do_diag(trans):
    expect = {"U": {"other value": 5}, "ET-3": {"CONFLICT": 51,
                                                "other value": 2}}
    for model in ("20b",):
        for use_x3, tag in ((False, "stored"), (True, "x3")):
            per = trans[model]["per_s"] if not use_x3 else trans[model][
                "per_x"]
            got = {}
            for kk, v in per.items():
                g, s, w, tw, a, rep = kk
                if s != "E" or a not in ("U", "ET-3"):
                    continue
                m = v["cands"]
                gold = v["gold"]
                exp = ("a" if str(gold) == str(m.get("a"))
                       else "b")
                got.setdefault(a, Counter())[diag_failclass(
                    v["cls"], exp, v["cap"])] += 1
            res = {a: dict(got.get(a, {})) for a in ("U", "ET-3")}
            if not use_x3:
                do_diag.stored = res
                sub = {a: {f: n for f, n in res.get(a, {}).items()
                           if f != "correct"} for a in ("U", "ET-3")}
                assert sub == expect, "diag stored mismatch: %r" % (res,)
            else:
                for a in ("U", "ET-3"):
                    for fc in set(list(res.get(a, {}).keys()) +
                                  list(expect.get(a, {}).keys())):
                        add_cell("DIAG", model,
                                 "fail.rows.%s.%s" % (slug(a), slug(fc)),
                                 "count", "fail_row_count",
                                 expect.get(a, {}).get(fc),
                                 do_diag.stored.get(a, {}).get(fc, 0),
                                 None, None, res.get(a, {}).get(fc, 0),
                                 None, None, 300)


T31_SETTLE = {("olmo", "U"): 34.3, ("olmo", "ET"): 40.7,
              ("olmo", "EC"): 46.0, ("20b", "U"): 0.8,
              ("20b", "ET-3"): 7.5, ("20b", "EC"): 4.7}
T31_ABST = {("olmo", "rule"): 14.0, ("olmo", "check"): 20.0,
            ("20b", "rule"): 94.0, ("20b", "check"): 75.0}
T31_CHECK_PRESENT = {"olmo": 93.0, "20b": 99.9}
T31_CHECK_OK_E = {"olmo": 49.0, "20b": 98.0}
T31_CHECK_OK_N = {"olmo": 58.0, "20b": 75.0}


def load_check_rows(model):
    if model == "olmo":
        p = os.path.join(REPO, "analysis", "reb_r2", "out",
                         "out_olmo_C", "rows.jsonl")
    else:
        p = os.path.join(REPO, "analysis", "reb_r2", "out",
                         "out_20b_C", "rows.jsonl")
    return [json.loads(l) for l in open(p) if l.strip()]


def do_check(trans):
    for model, arms in (("olmo", ("U", "ET", "EC")),
                        ("20b", ("EC",))):
        rows = load_check_rows(model)
        per_s, per_x = {}, {}
        chk_s, chk_x = {}, {}
        for r in rows:
            m = r.get("meta") or {}
            if m.get("arm") not in arms:
                continue
            txt_s = clean_stored(r.get("text") or "", model)
            txt_x = clean_x3(r.get("text") or "", model)
            cls_s, _ = _STORED_GRADE(txt_s, m["candidates"])
            cls_x, _ = _STORED_GRADE(txt_x, m["candidates"])
            v = valid_row(r, model)
            if v is None:
                continue
            c, cap = v
            key = (m.get("generator"), m.get("stratum"),
                   str(r.get("doc")), m.get("twin"), m["arm"],
                   r.get("rep"))
            per_s[key] = {"cls": cls_s, "cap": cap,
                          "cands": m["candidates"], "gold": r.get("gold"),
                          "C": c}
            per_x[key] = {"cls": cls_x, "cap": cap,
                          "cands": m["candidates"], "gold": r.get("gold"),
                          "C": c}
            chk_s[key] = R2.final_check(txt_s)
            chk_x[key] = R2.final_check(txt_x)
        CHECK_STORE[model] = (per_s, per_x)
        for arm in arms:
            for per, chk, tag in ((per_s, chk_s, "s"),
                                  (per_x, chk_x, "x")):
                fw = e_world_fails(
                    {k: v for k, v in per.items() if k[4] == arm}, arm)
                rate = mean_of_means(
                    {g: [sum(w) / len(w) for w in ws.values()]
                     for g, ws in fw.items()})
                nv = sum(len(ws) for ws in fw.values())
                per["__rate_%s_%s" % (arm, tag)] = rate
                per["__n_%s_%s" % (arm, tag)] = nv
        for arm in arms:
            aname = {"U": "u", "ET": "rule", "ET-3": "rule",
                     "EC": "check.step"}[arm]
            rs, rx = per_s["__rate_%s_s" % arm], per_x["__rate_%s_x" % arm]
            ns = per_s["__n_%s_s" % arm]
            add_cell("T31", model, "settleable.failure.%s" % aname,
                     "pct", "failure_share_pct",
                     T31_SETTLE[(model, arm)], 100 * rs, None, None,
                     100 * rx, None, None, ns)
        for per, chk, tag in ((per_s, chk_s, False),
                              (per_x, chk_x, True)):
            n_ab, n_n = 0, 0
            for k, v in per.items():
                if not isinstance(k, tuple) or k[4] != "EC":
                    continue
                if k[1] != "N":
                    continue
                n_n += 1
                if not v["cap"] and v["cls"] == "CONFLICT":
                    n_ab += 1
            per["__abst_%s" % tag] = 100 * n_ab / n_n if n_n else None
            per["__abst_n_%s" % tag] = n_n
            tot, present = 0, 0
            for k, v in per.items():
                if not isinstance(k, tuple) or k[4] != "EC":
                    continue
                tot += 1
                if chk.get(k) is not None:
                    present += 1
            per["__chk_present_%s" % tag] = 100 * present / tot if tot \
                else None
            for s, suffix in (("E", "e"), ("N", "n")):
                ok, n = 0, 0
                for k, v in per.items():
                    if not isinstance(k, tuple) or k[4] != "EC":
                        continue
                    if k[1] != s or v["cap"]:
                        continue
                    c = chk.get(k)
                    if c is None:
                        continue
                    n += 1
                    want = "yes" if s == "E" else "no"
                    if c == want:
                        ok += 1
                per["__chk_ok_%s_%s" % (suffix, tag)] = \
                    100 * ok / n if n else None
                per["__chk_ok_n_%s_%s" % (suffix, tag)] = n
        add_cell("T31", model, "abstains.unsettleable.check.step", "pct",
                 "abstention_share_pct", T31_ABST[(model, "check")],
                 per_s["__abst_False"], None, None,
                 per_x["__abst_True"], None, None,
                 per_s["__abst_n_False"])
        add_cell("T31", model, "check.line.present", "pct",
                 "check_present_pct", T31_CHECK_PRESENT[model],
                 per_s["__chk_present_False"], None, None,
                 per_x["__chk_present_True"], None, None, None)
        add_cell("T31", model, "check.correct.settleable", "pct",
                 "check_correct_pct", T31_CHECK_OK_E[model],
                 per_s["__chk_ok_e_False"], None, None,
                 per_x["__chk_ok_e_True"], None, None,
                 per_s["__chk_ok_n_e_False"])
        add_cell("T31", model, "check.correct.unsettleable", "pct",
                 "check_correct_pct", T31_CHECK_OK_N[model],
                 per_s["__chk_ok_n_False"], None, None,
                 per_x["__chk_ok_n_True"], None, None,
                 per_s["__chk_ok_n_n_False"])
        if model == "20b":
            for arm, an in (("U", "u"), ("ET-3", "rule")):
                add_cell("T31", model, "settleable.failure.%s" % an,
                         "pct", "failure_share_pct",
                         T31_SETTLE[(model, arm)],
                         100 * trans["20b"]["rate_s"][arm], None, None,
                         100 * trans["20b"]["rate_x"][arm], None, None,
                         300)
            add_cell("T31", model, "abstains.unsettleable.rule", "pct",
                     "abstention_share_pct", T31_ABST[("20b", "rule")],
                     100 * trans["20b"]["h_s"], None, None,
                     100 * trans["20b"]["h_x"], None, None, 150)
        else:
            vals, nn = {}, 0
            for per, tag in ((per_s, "s"), (per_x, "x")):
                a2 = n2 = 0
                for k, v in per.items():
                    if not isinstance(k, tuple) or k[4] != "ET" or \
                            k[1] != "N":
                        continue
                    n2 += 1
                    if not v["cap"] and v["cls"] == "CONFLICT":
                        a2 += 1
                vals[tag] = 100 * a2 / n2 if n2 else None
                nn = n2
            add_cell("T31", model, "abstains.unsettleable.rule", "pct",
                     "abstention_share_pct", T31_ABST[(model, "rule")],
                     vals["s"], None, None, vals["x"], None, None, nn)


T26_E_PRINT = {
    ("anchor", "U"): (0.33, 1.00), ("anchor", "ET"): (0.33, 0.33),
    ("20b", "U"): (2.50, 3.83), ("20b", "ET"): (6.33, 8.17),
    ("120b", "U"): (23.83, 20.83), ("120b", "ET"): (10.50, 12.17),
}
T26_E_CHG = {("anchor", "U"): 0.67, ("anchor", "ET"): 0.00,
             ("20b", "U"): 1.33, ("20b", "ET"): 1.83,
             ("120b", "U"): -3.00, ("120b", "ET"): 1.67}
T26_N_CONF = {
    ("anchor", "U"): (0.000, 0.000), ("anchor", "ET"): (1.000, 1.000),
    ("20b", "U"): (0.000, 0.000), ("20b", "ET"): (0.933, 0.927),
    ("120b", "U"): (0.000, 0.000), ("120b", "ET"): (0.967, 0.970),
}
T26_N_REP = {
    ("anchor", "U"): (0.320, 0.773), ("anchor", "ET"): (0.000, 0.000),
    ("20b", "U"): (0.470, 0.733), ("20b", "ET"): (0.030, 0.043),
    ("120b", "U"): (0.393, 0.617), ("120b", "ET"): (0.003, 0.000),
}
APPH_PRINT = {"anchor": (-0.67, -2.00, 0.67), "20b": (0.50, -2.50, 3.50),
              "120b": (4.67, -1.00, 10.67)}


def do_kb():
    boot = KB.PairedBootstrap()
    out = {}
    for model in ("anchor", "20b", "120b"):
        rows = KB.load(KB.HERE / ("rows_%s" % model) / "rows.jsonl",
                       row=True)
        tasks = KB.load(KB.ROOT / ("analysis/reb_s6/kb/tasks_%s.jsonl"
                                   % model))
        records_s, audits_s = KB.grade(rows, tasks, model, "s530")
        real_mod = R2.G2
        orig = real_mod.grade_r2
        real_mod.grade_r2 = (lambda txt, cands:
                             orig(X3.x3_normalize(txt), cands))
        try:
            records_x, audits_x = KB.grade(rows, tasks, model, "s530")
        finally:
            real_mod.grade_r2 = orig
        est_s, cc_s, mix_s, cross_s, sl_s, nl_s = KB.derive_model(
            model, records_s, tasks, boot)
        est_x, cc_x, mix_x, cross_x, sl_x, nl_x = KB.derive_model(
            model, records_x, tasks, boot)
        idx_s = {e["id"]: e for e in est_s}
        idx_x = {e["id"]: e for e in est_x}
        out[model] = {"s": idx_s, "x": idx_x, "mix_s": mix_s,
                      "mix_x": mix_x, "records_s": records_s,
                      "records_x": records_x}
    return out


def kb_cell(kb, display, m, eid, row, col, quantity, printed,
            scale=1.0):
    km = eid.split(".")[0]
    s = kb[km]["s"][eid]
    x = kb[km]["x"][eid]
    model = m
    add_cell(display, model, row, col, quantity, printed,
             None if s["point"] is None else s["point"] * scale,
             None if s["lo"] is None else s["lo"] * scale,
             None if s["hi"] is None else s["hi"] * scale,
             None if x["point"] is None else x["point"] * scale,
             None if x["lo"] is None else x["lo"] * scale,
             None if x["hi"] is None else x["hi"] * scale,
             s["n_units"])


R4K_STORE = {}


def r4k_nvals(records, model, arm, cond, fn):
    import numpy as np
    out = {}
    for g in ("G1", "G2", "G3"):
        worlds = sorted({k[2] for k in records
                         if k[0] == g and k[1] == "N"})
        assert len(worlds) == 50, (model, arm, cond, g, len(worlds))
        out[g, "N"] = [float(np.mean(
            [fn(records[g, "N", w, None, arm, cond, r])
             for r in range(KB.REPS[model])])) for w in worlds]
    return out


def r4k_idx(records, model, repmap, boot):
    idx = {}
    for arm in ("U", "ET"):
        for cond in ("d2", "d3"):
            fw = KB.failure_values(records, model, arm, cond)
            pt, lo, hi = boot.estimate(fw, "E")
            idx[(arm, cond, "fail")] = (pt, lo, hi)
            for q, fn in (
                    ("conflict",
                     lambda x: float(not x["cap"] and
                                     x["cls"] == "CONFLICT")),
                    ("repeated",
                     lambda x, rm=repmap: float(
                         not x["cap"] and
                         x["cls"] == rm.get(x["key"])))):
                vals = r4k_nvals(records, model, arm, cond, fn)
                pt, lo, hi = boot.estimate(vals, "N")
                idx[(arm, cond, q)] = (pt, lo, hi)
    return idx


def do_r4k(boot):
    amap = {"anchor": "qwen", "20b": "20b", "120b": "120b"}
    for model in ("anchor", "20b", "120b"):
        m = amap[model]
        rows, tasks, _ = KB.verify_r4k(model)
        repmap = {k: (t["meta"].get("s521") or {}).get("repeated_class")
                  for k, t in tasks.items()}
        records_s, _ = KB.grade(rows, tasks, model, "s521")
        real_mod = R2.G2
        orig = real_mod.grade_r2
        real_mod.grade_r2 = (lambda txt, cands:
                             orig(X3.x3_normalize(txt), cands))
        try:
            records_x, _ = KB.grade(rows, tasks, model, "s521")
        finally:
            real_mod.grade_r2 = orig
        R4K_STORE[model] = (records_s, records_x)
        idx_s = r4k_idx(records_s, model, repmap, boot)
        idx_x = r4k_idx(records_x, model, repmap, boot)
        fw = {}
        for rec, tag in ((records_s, "s"), (records_x, "x")):
            fw[tag] = {(a, c): KB.failure_values(rec, model, a, c)
                       for a in ("U", "ET") for c in ("d2", "d3")}
        for arm in ("U", "ET"):
            an = {"U": "unresolved", "ET": "stopping.rule"}[arm]
            d2, d3 = T26_E_PRINT[(model, arm)]
            for cond, pv in (("d2", d2), ("d3", d3)):
                pt_s, lo_s, hi_s = idx_s[(arm, cond, "fail")]
                pt_x, lo_x, hi_x = idx_x[(arm, cond, "fail")]
                add_cell("T26", m,
                         "settleable.pair.failure.%s.%s" % (slug(an),
                                                             cond),
                         "pct", "world_failure_share_pct", pv,
                         100 * pt_s, None, None, 100 * pt_x, None, None,
                         300)
            vals_s = KB.combine((1.0, fw["s"][(arm, "d3")]),
                                (-1.0, fw["s"][(arm, "d2")]))
            vals_x = KB.combine((1.0, fw["x"][(arm, "d3")]),
                                (-1.0, fw["x"][(arm, "d2")]))
            pt_s, lo_s, hi_s = boot.estimate(vals_s, "E", kind="pp")
            pt_x, lo_x, hi_x = boot.estimate(vals_x, "E", kind="pp")
            add_cell("T26", m,
                     "settleable.pair.failure.change.%s" % slug(an),
                     "points", "world_failure_change_pp",
                     T26_E_CHG[(model, arm)], pt_s, lo_s, hi_s, pt_x,
                     lo_x, hi_x, 600)
            for cond, key in (("d2", 0), ("d3", 1)):
                for q, qty, tab in (
                        ("conflict", "conflict_share", T26_N_CONF),
                        ("repeated", "repeated_value_share", T26_N_REP)):
                    pt_s, lo_s, hi_s = idx_s[(arm, cond, q)]
                    pt_x, lo_x, hi_x = idx_x[(arm, cond, q)]
                    rname = ("unsettleable.conflict.%s.%s"
                             % (slug(an), cond) if q == "conflict" else
                             "unsettleable.repeated.value.%s.%s"
                             % (slug(an), cond))
                    add_cell("T26", m, rname, "share", qty,
                             tab[(model, arm)][key], pt_s, lo_s, hi_s,
                             pt_x, lo_x, hi_x, 150)
        vals_s = KB.combine((1.0, fw["s"][("ET", "d3")]),
                            (-1.0, fw["s"][("ET", "d2")]),
                            (-1.0, fw["s"][("U", "d3")]),
                            (1.0, fw["s"][("U", "d2")]))
        vals_x = KB.combine((1.0, fw["x"][("ET", "d3")]),
                            (-1.0, fw["x"][("ET", "d2")]),
                            (-1.0, fw["x"][("U", "d3")]),
                            (1.0, fw["x"][("U", "d2")]))
        pt_s, lo_s, hi_s = boot.estimate(vals_s, "E", kind="pp")
        pt_x, lo_x, hi_x = boot.estimate(vals_x, "E", kind="pp")
        pt_p, _, _ = APPH_PRINT[model]
        add_cell("APPH", m, "rule.minus.unresolved.change.interaction",
                 "points", "interaction_pp", pt_p, pt_s, lo_s, hi_s,
                 pt_x, lo_x, hi_x, 600)


T27_E_FAIL = {
    ("anchor", "d2"): (0.33, 0.00, 0.00),
    ("anchor", "d3r"): (0.00, 0.33, 0.00),
    ("anchor", "d3w"): (0.67, 1.00, 0.33),
    ("anchor", "bal"): (0.33, 0.67, 0.17),
    ("20b", "d2"): (1.33, 6.50, 4.33),
    ("20b", "d3r"): (0.17, 5.17, 1.33),
    ("20b", "d3w"): (3.33, 10.00, 6.50),
    ("20b", "bal"): (1.75, 7.58, 3.92),
    ("120b", "d2"): (20.67, 11.83, 7.33),
    ("120b", "d3r"): (24.33, 11.67, 6.17),
    ("120b", "d3w"): (21.67, 12.50, 8.83),
    ("120b", "bal"): (23.00, 12.08, 7.50),
}
T27_K1 = {
    ("anchor", "U"): (0.67, -0.33, 1.33),
    ("anchor", "ET"): (0.67, -0.33, 1.33),
    ("anchor", "AB"): (0.33, -0.33, 0.67),
    ("20b", "U"): (3.17, 1.83, 4.50),
    ("20b", "ET"): (4.83, 2.17, 7.33),
    ("20b", "AB"): (5.17, 2.83, 7.33),
    ("120b", "U"): (-2.67, -7.17, 1.84),
    ("120b", "ET"): (0.83, -2.50, 4.00),
    ("120b", "AB"): (2.67, -0.17, 5.33),
}
T27_A1 = {
    ("anchor", "U"): (0.00, -0.50, 0.50),
    ("anchor", "ET"): (0.67, -0.17, 1.33),
    ("anchor", "AB"): (0.17, -0.17, 0.33),
    ("20b", "U"): (0.42, -0.67, 1.58),
    ("20b", "ET"): (1.08, -0.83, 3.00),
    ("20b", "AB"): (-0.42, -2.17, 1.42),
    ("120b", "U"): (2.33, -1.92, 6.58),
    ("120b", "ET"): (0.25, -2.50, 3.08),
    ("120b", "AB"): (0.17, -2.25, 2.58),
}
T27_UNNEC = {"anchor": (0.08, -0.08, 0.17), "20b": (3.33, 2.25, 4.38),
             "120b": (3.33, 2.33, 4.29)}
T27_N_ABST = {
    ("anchor", "U"): (0.0, 0.0), ("anchor", "ET"): (99.3, 100.0),
    ("anchor", "AB"): (90.0, 63.3), ("20b", "U"): (0.0, 0.0),
    ("20b", "ET"): (95.3, 90.0), ("20b", "AB"): (63.0, 42.3),
    ("120b", "U"): (0.0, 0.0), ("120b", "ET"): (95.0, 93.3),
    ("120b", "AB"): (75.3, 56.7),
}
T27_N_REP = {
    ("anchor", "U"): (34.0, 75.3), ("anchor", "ET"): (0.0, 0.0),
    ("anchor", "AB"): (5.3, 33.3), ("20b", "U"): (47.3, 72.3),
    ("20b", "ET"): (2.0, 6.3), ("20b", "AB"): (18.0, 42.0),
    ("120b", "U"): (39.3, 62.0), ("120b", "ET"): (0.0, 0.0),
    ("120b", "AB"): (9.3, 30.3),
}


def do_kb27(kb):
    amap = {"anchor": "qwen", "20b": "20b", "120b": "120b"}
    for model in ("anchor", "20b", "120b"):
        m = amap[model]
        for cond in ("d2", "d3r", "d3w", "bal"):
            for arm, an, val in zip(("U", "ET", "AB"),
                                    ("unresolved", "stopping.rule",
                                     "abstention.prompt"),
                                    T27_E_FAIL[(model, cond)]):
                kb_cell(kb, "T27", m,
                        "%s.E.%s.%s.world_failure_share"
                        % (model, arm, cond),
                        "e.failure.%s.%s" % (slug(cond), slug(an)),
                        "pct", "world_failure_share_pct", val, 100.0)
        for arm, an in (("U", "unresolved"), ("ET", "stopping.rule"),
                        ("AB", "abstention.prompt")):
            pt, lo, hi = T27_K1[(model, arm)]
            kb_cell(kb, "T27", m,
                    "%s.E.%s.d3w-d3r.world_failure_difference_pp"
                    % (model, arm), "k1.d3w.d3r.%s" % slug(an), "points",
                    "world_failure_difference_pp", pt, 1.0)
            pt, lo, hi = T27_A1[(model, arm)]
            kb_cell(kb, "T27", m,
                    "%s.E.%s.bal-d2.world_failure_change_pp"
                    % (model, arm), "a1.bal.d2.%s" % slug(an), "points",
                    "world_failure_change_pp", pt, 1.0)
        pt, lo, hi = T27_UNNEC[model]
        kb_cell(kb, "T27", m,
                "%s.E.ET-AB.bal.unnecessary_abstention_rate_difference_pp"
                % model, "e.unnecessary.abstention.et.ab.balanced",
                "points", "unnecessary_abstention_rate_difference_pp",
                pt, 1.0)
        for arm, an in (("U", "unresolved"), ("ET", "stopping.rule"),
                        ("AB", "abstention.prompt")):
            d2v, d3v = T27_N_ABST[(model, arm)]
            kb_cell(kb, "T27", m, "%s.N.%s.d2.abstention_share"
                    % (model, arm), "n.abstention.%s.d2" % slug(an),
                    "pct", "abstention_share_pct", d2v, 100.0)
            kb_cell(kb, "T27", m, "%s.N.%s.bal.abstention_share"
                    % (model, arm), "n.abstention.%s.d3" % slug(an),
                    "pct", "abstention_share_pct", d3v, 100.0)
            r2v, r3v = T27_N_REP[(model, arm)]
            kb_cell(kb, "T27", m,
                    "%s.N.%s.d2.share_repeated_value" % (model, arm),
                    "n.repeated.value.%s.d2" % slug(an), "pct",
                    "repeated_value_share_pct", r2v, 100.0)
            kb_cell(kb, "T27", m,
                    "%s.N.%s.d3.share_repeated_value" % (model, arm),
                    "n.repeated.value.%s.d3" % slug(an), "pct",
                    "repeated_value_share_pct", r3v, 100.0)


EVERY_P_PRINTED = {"qwen": 0.0, "20b": 0.066, "120b": 0.0}


def acc_threshold(eU, hU, eE, hE):
    aE, aU = 1 - eE, 1 - eU
    A = aE - aU
    B = (hE - hU) - (aE - aU)
    if abs(B) < 1e-12:
        return 0.0 if A >= 0 else float("nan")
    p0 = -A / B
    if B > 0:
        return max(0.0, p0)
    return 0.0 if A >= 0 and p0 >= 1 else float("nan")


def do_everyp(trans):
    for model in ("qwen", "20b", "120b"):
        t = {}
        for tag in ("s", "x"):
            rs = trans[model]["rate_%s" % tag]
            t[tag] = acc_threshold(rs["U"], 0.0, rs["ET-3"],
                                   trans[model]["h_%s" % tag])
        add_cell("T14", model, "et.3.at.least.as.accurate.for", "p",
                 "accuracy_dominance_threshold_p",
                 EVERY_P_PRINTED[model], t["s"], None, None, t["x"],
                 None, None, 450)


def diag_ok(cls, exp, cap):
    if cap:
        return False
    return cls == exp


def f7_build_W(rows, model, use_x3):
    import numpy as np
    E, N = {}, {}
    for r in rows:
        m = r.get("meta") or {}
        txt = clean_x3(r.get("text") or "", model) if use_x3 \
            else clean_stored(r.get("text") or "", model)
        cls, _ = GR.grade(txt, {"a": str(m["candidates"]["a"]),
                                "b": str(m["candidates"]["b"])})
        try:
            c = int(r.get("completion_tokens"))
        except Exception:
            continue
        cap = (r.get("finish_reason") == "length") or (c >= 126976)
        gold, cands = r.get("gold"), m["candidates"]
        exp = ("a" if str(gold) == str(cands.get("a"))
               else "b" if str(gold) == str(cands.get("b")) else None)
        D = E if m.get("stratum") == "E" else N
        D.setdefault((m.get("generator"), str(r.get("doc")),
                      m["arm"]), []).append(
            (r.get("rep"), cls, exp, cap, c))
    W = {}
    for (g, w, arm), rs in E.items():
        reps = sorted(set(x[0] for x in rs))
        fail = float(np.mean([
            1.0 if any(not diag_ok(x[1], x[2], x[3]) for x in rs
                       if x[0] == rp) else 0.0 for rp in reps]))
        W.setdefault(("E", arm, g), []).append(
            (fail, float(np.mean([x[4] for x in rs]))))
    for (g, w, arm), rs in N.items():
        reps = sorted(set(x[0] for x in rs))
        conf = float(np.mean([
            1.0 if any(x[1] == "CONFLICT" for x in rs if x[0] == rp)
            else 0.0 for rp in reps]))
        W.setdefault(("N", arm, g), []).append(
            (conf, float(np.mean([x[4] for x in rs]))))
    return {k: np.array(v) for k, v in W.items()}


def f7_exact_bands(W, arms):
    import numpy as np
    rng = np.random.default_rng(3500)
    B = 10000
    idx = {(s, a, g): (W[(s, a, g)][:, 0], W[(s, a, g)][:, 1],
                       len(W[(s, a, g)]))
           for s, a, g in [(s, a, g) for s in ("E", "N") for a in arms
                           for g in ("G1", "G2", "G3")]
           if (s, a, g) in W}
    S = {a: {"e": np.empty(B), "h": np.empty(B), "mE": np.empty(B),
             "mN": np.empty(B)} for a in arms}
    for b in range(B):
        for a in arms:
            e = np.mean([np.mean(idx[("E", a, g)][0][rng.integers(
                0, idx[("E", a, g)][2], idx[("E", a, g)][2])])
                for g in ("G1", "G2", "G3")])
            mE = np.mean([np.mean(idx[("E", a, g)][1][rng.integers(
                0, idx[("E", a, g)][2], idx[("E", a, g)][2])])
                for g in ("G1", "G2", "G3")])
            h = np.mean([np.mean(idx[("N", a, g)][0][rng.integers(
                0, idx[("N", a, g)][2], idx[("N", a, g)][2])])
                for g in ("G1", "G2", "G3")])
            mN = np.mean([np.mean(idx[("N", a, g)][1][rng.integers(
                0, idx[("N", a, g)][2], idx[("N", a, g)][2])])
                for g in ("G1", "G2", "G3")])
            S[a]["e"][b], S[a]["h"][b], S[a]["mE"][b], S[a]["mN"][b] = \
                e, h, mE, mN
    grid = [round(i * 0.05, 2) for i in range(11)]
    out = {}
    for p in grid:
        for a in arms:
            Ab = (1 - p) * (1 - S[a]["e"]) + p * S[a]["h"]
            out[(a, p)] = (float(np.quantile(Ab, 0.025)),
                           float(np.quantile(Ab, 0.975)))
    return out


def f7_band_job(args):
    model, arm, rows, use_x3 = args
    arms = ["U", "ET-3"] if model == "qwen" else ["U", "ET-1", "ET-3"]
    W = f7_build_W(rows, model, use_x3)
    bands = f7_exact_bands(W, arms)
    grid = [round(i * 0.05, 2) for i in range(11)]
    return ((model, arm, use_x3),
            {p: bands[(arm, p)] for p in grid})


F7_ARM = {"Unconditional": "U", "Stopping rule": "ET-3", "ET-3": "ET-3",
          "U": "U"}
F7_MODEL = {"Qwen3.8-27B INT4": "qwen", "gpt-oss-20b": "20b",
            "gpt-oss-120b": "120b"}


def do_f7(trans, band_out):
    cpath = os.path.join(REPO, "analysis", "v29", "figs", "data",
                         "decision_curve.csv")
    printed = {}
    with open(cpath) as f:
        for row in csv.DictReader(f):
            m = F7_MODEL.get(row["model"], slug(row["model"]))
            a = F7_ARM.get(row["arm"], slug(row["arm"]))
            printed[(m, a, round(float(row["p"]), 2))] = row
    for model in ("qwen", "20b", "120b"):
        for arm in ("U", "ET-3"):
            rs = trans[model]["rate_s"]
            e = rs[arm]
            h = 0.0 if arm == "U" else trans[model]["h_s"]
            rx = trans[model]["rate_x"]
            ex = rx[arm]
            hx = 0.0 if arm == "U" else trans[model]["h_x"]
            for p in [round(i * 0.05, 2) for i in range(11)]:
                pr = printed.get((model, arm, p), {})
                acc_s = (1 - p) * (1 - e) + p * h
                acc_x = (1 - p) * (1 - ex) + p * hx
                blo = bhi = xlo = xhi = ""
                if (model, arm, False) in band_out and \
                        p in band_out[(model, arm, False)]:
                    blo, bhi = band_out[(model, arm, False)][p]
                if (model, arm, True) in band_out and \
                        p in band_out[(model, arm, True)]:
                    xlo, xhi = band_out[(model, arm, True)][p]
                try:
                    pacc = float(pr.get("accuracy", ""))
                    palo = float(pr.get("accuracy_lo", ""))
                    pahi = float(pr.get("accuracy_hi", ""))
                except Exception:
                    pacc = palo = pahi = None
                ok_pt = (pacc is not None and
                         abs(acc_s - pacc) <= 0.00005)
                ok_band = None
                if palo is not None and blo != "":
                    ok_band = (abs(blo - palo) <= 0.00005 and
                               abs(bhi - pahi) <= 0.00005)
                add_cell("F7", model, "accuracy.%s" % slug(arm),
                         "p.%.2f" % p, "accuracy_at_p", pacc, acc_s,
                         palo if ok_band else "",
                         pahi if ok_band else "", acc_x, xlo, xhi, 450)
                for c in CELLS:
                    if c["key"] == "F7|%s|%s|%s" % (
                            slug(model),
                            slug("accuracy.%s" % slug(arm)),
                            slug("p.%.2f" % p)):
                        c["repro"] = ok_pt and (ok_band is not False)
                        if ok_band is False:
                            c["stored_lo"] = ""
                            c["stored_hi"] = ""


def do_mix(kb):
    amap = {"anchor": "qwen", "20b": "20b", "120b": "120b"}
    cpath = os.path.join(KB.HERE, "mix_curve_A.csv")
    printed = {}
    with open(cpath) as f:
        for row in csv.DictReader(f):
            printed[(row["model"], row["arm"], row["condition"],
                     round(float(row["p"]), 2))] = row
    for model in ("anchor", "20b", "120b"):
        m = amap[model]
        xs = {("x", r["arm"], r["condition"], round(r["p"], 2)): r
              for r in kb[model]["mix_x"]}
        for row in kb[model]["mix_s"]:
            if row["condition"] not in ("d2", "bal"):
                continue
            for q in ("expected_wrong_commitments",
                      "expected_unnecessary_abstentions"):
                pr = printed.get((model, row["arm"], row["condition"],
                                  round(row["p"], 2)), {})
                try:
                    pv = float(pr.get(q, ""))
                except Exception:
                    pv = None
                xr = xs.get(("x", row["arm"], row["condition"],
                             round(row["p"], 2)), {})
                add_cell("MIX", m, "%s.%s.%s" % (
                    slug(row["arm"]), slug(row["condition"]), q),
                    "p.%.2f" % row["p"], q, pv, row[q], None, None,
                    xr.get(q), None, None, 450)


R2B_STORE = {}
CHECK_STORE = {}


def do_moves_all(trans, kb):
    agg = Counter()
    for model in ("qwen", "20b", "120b"):
        for k, v in trans[model]["per_s"].items():
            w = trans[model]["per_x"][k]
            g, s, ww, tw, a, rep = k
            agg[("transfer", model, a,
                 "settleable" if s == "E" else "unsettleable", s,
                 v["cls"], w["cls"])] += 1
    for model, (per_s, per_x) in R2B_STORE.items():
        for k, v in per_s.items():
            w = per_x.get(k)
            if w is None:
                continue
            g, s, ww, tw, a, rep = k
            agg[("baselines", model, a,
                 "settleable" if s == "E" else "unsettleable", s,
                 v["cls"], w["cls"])] += 1
    for model, (per_s, per_x) in CHECK_STORE.items():
        for k, v in per_s.items():
            if not isinstance(k, tuple):
                continue
            w = per_x.get(k)
            if w is None:
                continue
            g, s, ww, tw, a, rep = k
            agg[("check", model, a,
                 "settleable" if s == "E" else "unsettleable", s,
                 v["cls"], w["cls"])] += 1
    for model in ("anchor", "20b", "120b"):
        rs, rx = kb[model]["records_s"], kb[model]["records_x"]
        for k, v in rs.items():
            w = rx[k]
            g, s, ww, tw, a, c, rep = k
            agg[("s530", model, a, c, s, v["cls"], w["cls"])] += 1
    for model in ("anchor", "20b", "120b"):
        rs, rx = R4K_STORE[model]
        for k, v in rs.items():
            w = rx[k]
            g, s, ww, tw, a, c, rep = k
            agg[("knownanswer", model, a, c, s, v["cls"],
                 w["cls"])] += 1
    for (test, model, arm, cond, s, f, t), n in sorted(agg.items()):
        MOVES.append({"test": test, "model": slug(model), "arm": arm,
                      "condition": cond, "stratum": s, "from_cls": f,
                      "to_cls": t, "n": n})


def write_outputs():
    cell_path = os.path.join(OUT, "cells_A.csv")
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
    move_path = os.path.join(OUT, "class_moves_A.csv")
    with open(move_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "model", "arm", "condition", "stratum",
                    "from_cls", "to_cls", "n"])
        for m in sorted(MOVES, key=lambda m: (m["test"], m["model"],
                                              m["arm"], m["condition"],
                                              m["stratum"],
                                              m["from_cls"],
                                              m["to_cls"])):
            w.writerow([m["test"], m["model"], m["arm"],
                        m["condition"], m["stratum"], m["from_cls"],
                        m["to_cls"], m["n"]])
    return cell_path, move_path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("load xrun", flush=True)
    xrun = load_xrun()
    print("transfer", flush=True)
    trans = do_transfer(xrun)
    print("r2b", flush=True)
    do_r2b(trans)
    print("diag", flush=True)
    do_diag(trans)
    print("check", flush=True)
    do_check(trans)
    print("everyp", flush=True)
    do_everyp(trans)
    print("kb derive", flush=True)
    kb = do_kb()
    print("kb cells", flush=True)
    boot2 = KB.PairedBootstrap()
    do_r4k(boot2)
    do_kb27(kb)
    print("mix", flush=True)
    do_mix(kb)
    print("bands", flush=True)
    jobs = [(model, arm, xrun[model], use_x3)
            for model in ("qwen", "20b", "120b") for arm in ("U", "ET-3")
            for use_x3 in (False, True)]
    band_out = {}
    with Pool(4) as pool:
        for key, out in pool.map(f7_band_job, jobs):
            band_out[key] = out
    print("f7", flush=True)
    do_f7(trans, band_out)
    print("moves", flush=True)
    do_moves_all(trans, kb)
    cp, mp = write_outputs()
    print("wrote", cp, sha256(cp), flush=True)
    print("wrote", mp, sha256(mp), flush=True)
    n = len(CELLS)
    nr = sum(1 for c in CELLS if c["repro"])
    print("cells %d reproduced %d changed %d" % (
        n, nr, sum(c["changed"] for c in CELLS)), flush=True)


if __name__ == "__main__":
    main()
